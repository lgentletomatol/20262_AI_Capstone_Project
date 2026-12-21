"""Require current-kernel program replay before supplemental GPU optimization.

Successful replays are cached by public program, input bytes and implementation.
The frozen dataset and prior audit results are never edited by this gate.
"""
import argparse,hashlib,json,os,time,uuid
from pathlib import Path
from training.batch import ROOT,atomic

POLICY='current_public_program_replay_v1'
CACHE=ROOT/'out/program_replay_cache'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract():
    paths=list((ROOT/'step_agent').rglob('*.py'))
    paths += [ROOT/'training'/name for name in ['replay_program.py','program_gate.py','verify_pair.py','evaluate_pair.py','solve_pair.py','audit_observation_drift.py']]
    paths += list((ROOT/'training').glob('*checks.py'))
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def identity(row,code=None):
    calls=[]
    for message in row['messages']:
        for call in message.get('tool_calls',[]):
            f=call['function'];args=f['arguments']
            calls.append({'id':call['id'],'name':f['name'],'args':json.loads(args) if isinstance(args,str) else args})
    # Exported paths in tool results control subsequent input redirection.
    returns=[m for m in row['messages'] if m.get('role')=='tool']
    metadata={k:v for k,v in row.items() if k not in {'messages','tools','trace_path','training_final_report_policy','teacher_final_report_sha256'}}
    inputs={str(Path(row[k]).resolve()):sha(row[k]) for k in ['source','reference']}
    if inputs[str(Path(row['source']).resolve())]!=row['source_sha256']:raise ValueError('Source changed')
    signature={'policy':POLICY,'contract':code or contract(),'inputs':inputs,'metadata':metadata,'calls':calls,'returns':returns}
    return hashlib.sha256(json.dumps(signature,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),inputs


def publish(row,out,result,initial_key,initial_contract):
    if not result.get('passed'):return
    current_contract=contract()
    key,inputs=identity(row,current_contract);out=Path(out).resolve()
    if current_contract!=initial_contract or key!=initial_key:return
    CACHE.mkdir(parents=True,exist_ok=True)
    record={'key':key,'inputs':inputs,'result':str(out/'result.json'),'result_sha256':sha(out/'result.json'),'after':str(out/'after.step'),'after_sha256':sha(out/'after.step')}
    # Auxiliary STEP/SVG/STL/PNG/manifest outputs are part of the proof too.
    # A valid primary STEP must not mask a deleted or changed drawing/part.
    record['artifacts']={str(path.resolve()):sha(path) for path in sorted(out.rglob('*'))
                         if path.is_file() and path.suffix.lower() in {'.step','.stp','.stl','.svg','.png','.json'}
                         and 'implementation' not in path.relative_to(out).parts}
    # Independent audits can finish the same program concurrently.
    destination=CACHE/(key+'.json');temporary=CACHE/(key+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2));temporary.replace(destination)


def cached(key):
    try:
        record=json.loads((CACHE/(key+'.json')).read_text())
        if record['key']!=key:return None
        for path,expected in [(record['result'],record['result_sha256']),(record['after'],record['after_sha256'])]:
            if sha(path)!=expected:return None
        if not record.get('artifacts'):return None
        for path,expected in record['artifacts'].items():
            if sha(path)!=expected:return None
        if not json.loads(Path(record['result']).read_text()).get('passed'):return None
        return record
    except (OSError,ValueError,KeyError):return None


def validate(data):
    data=Path(data)
    if (data/'quality_hold.json').exists():raise ValueError('Dataset has an unresolved quality hold')
    result=json.loads((data/'program_gate.json').read_text())
    if not result.get('passed') or result.get('policy')!=POLICY:raise ValueError('Full program replay gate has not passed')
    if result.get('contract')!=contract():raise ValueError('Program replay implementation changed')
    if result.get('manifest_sha256')!=sha(data/'manifest.json'):raise ValueError('Program replay dataset manifest changed')
    for path,expected in result['checked_files'].items():
        if sha(path)!=expected:raise ValueError('Program replay input or evidence changed: '+path)
    return result


def run(data,out,hours=24):
    from training.replay_corpus import run as replay_all
    data=Path(data).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    if (data/'quality_hold.json').exists():raise ValueError('Dataset has an unresolved quality hold')
    started=time.monotonic();code=contract();manifest_hash=sha(data/'manifest.json');manifest=json.loads((data/'manifest.json').read_text());checked={}
    rows=[]
    for name in ['train.jsonl','validation.jsonl','test.jsonl']:
        path=data/name;actual=sha(path)
        if actual!=manifest['files'][name]:raise ValueError('Frozen dataset changed')
        checked[str(path)]=actual;rows.extend(json.loads(line) for line in path.read_text().splitlines())
    if not rows or len({r['id'] for r in rows})!=len(rows):raise ValueError('Empty dataset or duplicate IDs')
    missing=[];keys={}
    for row in rows:
        key,inputs=identity(row,code);keys[row['id']]=key;checked.update(inputs)
        if not cached(key):missing.append(row)
    atomic(out/'plan.json',{'selected':len(rows),'cached':len(rows)-len(missing),'missing':len(missing),'contract':code})
    if missing:
        subset=out/'missing';subset.mkdir();atomic(subset/'manifest.json',{'scope':'Replay-only subset of frozen dataset'})
        (subset/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in missing))
        for split in ['validation','test']:(subset/(split+'.jsonl')).write_text('')
        remaining=hours-(time.monotonic()-started)/3600
        if remaining<=0:raise RuntimeError('Program replay time budget exhausted')
        replay_all(subset,out/'replay',jobs=2,timeout=180,all_rows=True,hours=remaining,min_free_gib=10)
    failures=[];evidence=[]
    for row in rows:
        record=cached(keys[row['id']])
        if not record:failures.append(row['id']);continue
        checked[record['result']]=record['result_sha256'];checked[record['after']]=record['after_sha256']
        checked.update(record['artifacts'])
        evidence.append({'id':row['id'],'key':keys[row['id']],'result':record['result']})
    if contract()!=code:raise RuntimeError('Implementation changed during program replay')
    result={'policy':POLICY,'passed':not failures,'selected':len(rows),'passed_rows':len(evidence),'failed_or_incomplete_ids':failures,'contract':code,'manifest_sha256':manifest_hash,'checked_files':checked,'scope':'All frozen rows replayed; no Qwen competence or full prompt semantic certification.'}
    atomic(out/'evidence.json',evidence);atomic(out/'result.json',result)
    atomic(data/'program_gate.json',result)
    if result['passed']:
        try:validate(data)
        except Exception:
            result['passed']=False;atomic(out/'result.json',result);atomic(data/'program_gate.json',result)
            raise
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--hours',type=float,default=24);a=p.parse_args()
    r=run(a.data,a.out,a.hours)
    print(json.dumps({k:v for k,v in r.items() if k!='checked_files'},ensure_ascii=False),flush=True)
    raise SystemExit(0 if r['passed'] else 1)
