"""Check holdout isolation across sequential training snapshots."""
import hashlib,json
from pathlib import Path

def rows(data,split):
    return [json.loads(line) for line in (Path(data)/(split+'.jsonl')).read_text().splitlines()]

def audit(previous_data,current_data,adapter=None):
    previous_data=Path(previous_data);current_data=Path(current_data)
    digest=hashlib.sha256((previous_data/'manifest.json').read_bytes()).hexdigest()
    if adapter is not None:
        state=json.loads((Path(adapter).parent/'state.json').read_text())
        if state['data_sha256']!=digest:raise ValueError('Initial adapter does not match the declared previous data manifest')
    prior={split:rows(previous_data,split) for split in ('train','validation','test')}
    current={split:rows(current_data,split) for split in ('train','validation','test')}
    checks=[]
    for before,after in [('train','validation'),('train','test'),('validation','test')]:
        for key in ('group','source_sha256'):
            overlap={r[key] for r in prior[before]} & {r[key] for r in current[after]}
            checks.append({'previous_split':before,'current_split':after,'key':key,'overlap_count':len(overlap),'examples':sorted(overlap)[:10]})
    return {'ready':all(c['overlap_count']==0 for c in checks),'previous_manifest_sha256':digest,'previous_data':str(previous_data.resolve()),'current_data':str(current_data.resolve()),'checks':checks,'note':'Repeated evaluation of a test group is possible; unseen here means not used for optimization.'}
