"""Resumable paired-data search, one killable process per CAD case, bounded disk/CPU/time."""
import argparse,concurrent.futures,datetime,hashlib,json,os,random,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)

def task(pair,out,timeout):
    ident=hashlib.sha256(str(pair).encode()).hexdigest()[:20];dest=out/'cases'/ident
    if (dest/'training.json').exists():
        cached={'pair':str(pair),'out':str(dest),'requires_independent_preparation':True}
        try:
            row=json.loads((dest/'training.json').read_text())
            if not row.get('verified'):
                return {**cached,'status':'quarantined_cached','reason':'Candidate is not verified; preserve its audit and original trace'}
            result=json.loads((dest/'result.json').read_text())
            complete=(result.get('accepted') and result.get('checks') and all(c['ok'] for c in result['checks'])
                      and (dest/'after.step').is_file() and Path(row['reference']).is_file()
                      and hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()==row['source_sha256'])
            return {**cached,'status':'accepted_cached' if complete else 'incomplete_cached'}
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            return {**cached,'status':'incomplete_cached'}
    log=out/'logs'/f'{ident}.log'
    try:
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with log.open('w') as f:
            p=subprocess.run([sys.executable,'-m','training.solve_pair',str(pair),'--out',str(dest)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        lines=log.read_text(errors='replace').splitlines();result=json.loads(lines[-1]) if lines else {'status':'no_output'}
    except subprocess.TimeoutExpired: result={'status':'timeout'}
    except Exception as e:result={'status':'error','error':repr(e)}
    result['pair']=str(pair);return result

def main():
    if (ROOT/'out/PRIMITIVES_FIRST.json').exists():
        print('Dataset generation held until primitive implementation is complete.',flush=True)
        return
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=10000);p.add_argument('--jobs',type=int,default=2);p.add_argument('--timeout',type=int,default=90);p.add_argument('--hours',type=float,default=48);a=p.parse_args()
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True);(out/'cases').mkdir(exist_ok=True)
    # Exclusive lock prevents duplicate detached launches against the same output.
    import fcntl
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger=out/'ledger.jsonl';done=set();counts={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            done.add(r['pair']);counts[r['status']]=counts.get(r['status'],0)+1
    pairs=[]
    raw=Path(os.environ.get('BREPEDIT_ROOT','datasets/BrepEDIT240K/raw'))
    for src in ('brepler','cad_editor'):
        # Prioritize small simple parts, deterministic shuffle within size buckets.
        entries=[p.parent for p in (raw/src).rglob('before.step') if (p.parent/'after.step').exists()]
        random.Random(71).shuffle(entries);entries.sort(key=lambda p:(p/'before.step').stat().st_size//100000)
        pairs.extend(entries)
    pairs=[x for x in pairs if str(x) not in done][:a.limit]
    atomic(out/'inventory.json',{'remaining_selected':len(pairs),'previously_processed':len(done),'datasets':['BrepEDIT240K'],'split':'group-hash by source shape; priority regression excluded'})
    deadline=time.time()+a.hours*3600;it=iter(pairs);pending={};completed=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool,ledger.open('a',buffering=1) as f:
        while True:
            while len(pending)<a.jobs and time.time()<deadline and shutil.disk_usage(out).free>8*1024**3 and not (ROOT/'out/PRIMITIVES_FIRST.json').exists():
                pair=next(it,None)
                if pair is None:break
                fut=pool.submit(task,pair,out,a.timeout);pending[fut]=pair
            if not pending:break
            finished,_=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in finished:
                pending.pop(fut);r=fut.result();f.write(json.dumps(r,ensure_ascii=False)+'\n');counts[r['status']]=counts.get(r['status'],0)+1;completed+=1
            atomic(out/'status.json',{'state':'running','pid':os.getpid(),'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'counts':counts,'completed_this_run':completed,'in_flight':list(map(str,pending.values()))})
    atomic(out/'status.json',{'state':'finished','counts':counts,'completed_this_run':completed,'stop':'queue_or_time_or_disk_limit'})

if __name__=='__main__':main()
