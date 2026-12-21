"""Bind every saved get_model core observation to a current successful replay.

This is an additional data gate, not a change to kernel/replay cache identity.
Bookkeeping fields are ignored; units, bounds, volume, features and faces must
match at every observation, including after edits. Other tool outputs and full
prompt semantics are outside this check's scope.
"""
import argparse,hashlib,json
from pathlib import Path
from training.audit_observation_drift import compare
POLICY='all_get_model_core_observations_v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(content):
    if isinstance(content,list):content='\n'.join(x.get('text','') for x in content if x.get('type')=='text')
    result=json.loads(content)
    if not isinstance(result,dict):raise ValueError('Model observation is not an object')
    return result


def saved_models(row):
    names={c['id']:c['function']['name'] for m in row['messages'] for c in m.get('tool_calls',[])}
    return [decode(m['content']) for m in row['messages'] if m.get('role')=='tool' and names.get(m.get('tool_call_id'))=='get_model']


def current_models(events):
    result=[]
    for event in events:
        d=event.get('data',{})
        if event.get('kind')=='tool' and d.get('name')=='get_model':
            if d.get('is_error'):raise ValueError('Replay get_model failed')
            result.append(decode(d['content']))
    return result


def compare_models(before,now):
    differences=[]
    if len(before)!=len(now):differences.append({'field':'observation_count','saved':len(before),'current':len(now)})
    for index,(old,new) in enumerate(zip(before,now)):
        changed=compare(old,new)
        if changed:differences.append({'observation_index':index,'differences':changed})
    return differences


def audit(data):
    from training.program_gate import validate as validate_programs
    from training.batch import atomic
    data=Path(data).resolve();gate=validate_programs(data);audit_code=sha(__file__);comparison_code=sha(Path(__file__).with_name('audit_observation_drift.py'));gate_hash=sha(data/'program_gate.json')
    evidence={}
    for path in gate['checked_files']:
        p=Path(path)
        if p.name!='result.json' or str(p.parent/'after.step') not in gate['checked_files']:continue
        result=json.loads(p.read_text())
        if result.get('passed') and result.get('id'):
            if result['id'] in evidence:raise ValueError('Duplicate replay result identity')
            events=p.parent/'events.json'
            if str(events) not in gate['checked_files']:raise ValueError('Replay observations are not byte-bound evidence')
            evidence[result['id']]=events
    count=0;observations=0;failures=[]
    for split in ['train','validation','test']:
        with (data/(split+'.jsonl')).open() as stream:
            for line in stream:
                row=json.loads(line);count+=1
                try:
                    before=saved_models(row);now=current_models(json.loads(evidence[row['id']].read_text()));observations+=len(before)
                    differences=compare_models(before,now)
                    if differences:failures.append({'id':row['id'],'split':split,'differences':differences})
                except (OSError,ValueError,KeyError) as error:failures.append({'id':row['id'],'split':split,'error':repr(error)})
    if sha(__file__)!=audit_code or sha(Path(__file__).with_name('audit_observation_drift.py'))!=comparison_code or sha(data/'program_gate.json')!=gate_hash:
        raise ValueError('Observation audit implementation or gate changed during checking')
    result={'policy':POLICY,'passed':count==gate['selected'] and not failures,'selected':count,'model_observations':observations,'failures':failures,'manifest_sha256':sha(data/'manifest.json'),'program_gate_sha256':gate_hash,'audit_code_sha256':audit_code,'comparison_code_sha256':comparison_code,'contract':gate['contract'],'scope':'All get_model core observations, including post-edit observations, match byte-bound successful current replays. Not all tool-return fields, full prompt semantics, optimization or Qwen competence.'}
    atomic(data/'observation_consistency.json',result)
    return result


def validate(data):
    from training.program_gate import validate as validate_programs
    data=Path(data);gate=validate_programs(data);result=json.loads((data/'observation_consistency.json').read_text())
    if not result.get('passed') or result.get('policy')!=POLICY:raise ValueError('All model observations have not passed consistency checks')
    expected={'manifest_sha256':sha(data/'manifest.json'),'program_gate_sha256':sha(data/'program_gate.json'),'audit_code_sha256':sha(__file__),'comparison_code_sha256':sha(Path(__file__).with_name('audit_observation_drift.py')),'contract':gate['contract']}
    for key,value in expected.items():
        if result.get(key)!=value:raise ValueError('Observation consistency proof changed: '+key)
    if result.get('selected')!=gate['selected'] or result.get('failures'):raise ValueError('Incomplete observation consistency proof')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);a=p.parse_args();result=audit(a.data)
    print(json.dumps({k:v for k,v in result.items() if k!='failures'},ensure_ascii=False),flush=True)
    raise SystemExit(0 if result['passed'] else 1)
