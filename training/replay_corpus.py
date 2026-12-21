"""Bounded CPU replay of diverse recorded training programs; no optimizer work."""
import sys
import argparse,collections,concurrent.futures,hashlib,json,os,signal,subprocess,time,shutil
from pathlib import Path
from training.batch import ROOT,atomic


def select(data,all_rows=False):
    if all_rows:
        return [json.loads(line) for split in ['train','validation','test']
                for line in (Path(data)/(split+'.jsonl')).read_text().splitlines()]
    selected=[];families=set();real_signatures=set();groups=set()
    with (Path(data)/'train.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['group'] in groups:continue
            if row.get('provenance')=='BrepEDIT240K':
                signature=tuple(c['function']['name'] for m in row['messages'] for c in m.get('tool_calls',[]) if c['function']['name'] not in {'get_model','export_step','request_tool_group'})
                if len(real_signatures)>=8 or signature in real_signatures:continue
                real_signatures.add(signature)
            else:
                family=(row.get('provenance'),row.get('family'))
                if family in families:continue
                families.add(family)
            groups.add(row['group']);selected.append(row)
    return selected


def worker(row_file,out,timeout):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with out.with_suffix('.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-m','training.replay_program','--row',str(row_file),'--out',str(out)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            return {'id':out.name,'passed':False,'category':'timeout','out':str(out)}
    if code or not (out/'result.json').exists():return {'id':out.name,'passed':False,'category':'worker_error','returncode':code,'out':str(out)}
    result=json.loads((out/'result.json').read_text())
    return {'id':out.name,'passed':result['passed'],'category':'pass' if result['passed'] else 'replay_failed','out':str(out),'seconds':result['seconds'],'calls_executed':result['calls_executed']}


def run(data,out,jobs=2,timeout=180,all_rows=False,hours=24,min_free_gib=10):
    data=Path(data).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);(out/'rows').mkdir();(out/'cases').mkdir()
    rows=select(data,all_rows);counts=collections.Counter();results=[]
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate case IDs cannot share output directories')
    scope=('All frozen train, validation and test programs; no model inputs or optimization.' if all_rows else 'One training-source program per family and up to eight distinct real-data call sequences. Does not certify every dataset row or model quality.')
    atomic(out/'plan.json',{'pid':os.getpid(),'data':str(data),'data_manifest_sha256':hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),'selected':len(rows),'jobs':jobs,'timeout_seconds':timeout,'hours':hours,'min_free_gib':min_free_gib,'all_rows':all_rows,'rows':[{'id':r['id'],'group':r['group'],'provenance':r.get('provenance'),'family':r.get('family')} for r in rows],'scope':scope})
    deadline=time.monotonic()+hours*3600;remaining=iter(rows);pending={};stop_reason=None
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool,(out/'ledger.jsonl').open('w',buffering=1) as ledger:
        while True:
            while len(pending)<jobs and stop_reason is None:
                if time.monotonic()>=deadline:stop_reason='time_limit';break
                if shutil.disk_usage(out).free<min_free_gib*1024**3:stop_reason='disk_limit';break
                row=next(remaining,None)
                if row is None:break
                row_file=out/'rows'/(row['id']+'.json');atomic(row_file,row)
                future=pool.submit(worker,row_file,out/'cases'/row['id'],min(timeout,max(1,deadline-time.monotonic())))
                pending[future]=row
            if not pending:break
            finished,_=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                row=pending.pop(future)
                try:result=future.result()
                except Exception as error:result={'id':row['id'],'passed':False,'category':'worker_error','error':repr(error)}
                result.update(provenance=row.get('provenance'),family=row.get('family'));results.append(result);counts[result['category']]+=1
                ledger.write(json.dumps(result,ensure_ascii=False)+'\n')
            atomic(out/'status.json',{'stage':'replaying','pid':os.getpid(),'selected':len(rows),'completed':len(results),'counts':dict(counts),'active_ids':[r['id'] for r in pending.values()],'stop_reason':stop_reason})
    complete=len(results)==len(rows)
    result={'stage':'complete' if complete else 'stopped_with_limits','passed':bool(rows) and complete and all(r['passed'] for r in results),'selected':len(rows),'completed':len(results),'counts':dict(counts),'stop_reason':stop_reason,'failures':[r for r in results if not r['passed']],'scope':'Recorded programs replayed using current public tools and independent final checks; no Qwen inference or training.'}
    atomic(out/'result.json',result);atomic(out/'status.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--out',required=True);parser.add_argument('--jobs',type=int,default=2);parser.add_argument('--timeout',type=float,default=180);parser.add_argument('--all-rows',action='store_true');parser.add_argument('--hours',type=float,default=24);parser.add_argument('--min-free-gib',type=float,default=10);args=parser.parse_args()
    if args.jobs<1 or args.timeout<=0 or args.hours<=0 or args.min_free_gib<=0:parser.error('Positive worker count and resource limits required')
    print(json.dumps(run(args.data,args.out,args.jobs,args.timeout,args.all_rows,args.hours,args.min_free_gib),ensure_ascii=False),flush=True)
