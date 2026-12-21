"""Response-level deduplication across dataset IDs; no fuzzy geometry claims."""
import hashlib,json
from pathlib import Path
READ_ONLY={'get_model','render_views','export_step','inspect_body','analyze_encoder','measure','measure_capacity','compare_bodies','inspect_body_faces','inspect_body_edges','section_body','section_plane','request_tool_group'}

def canonical(value):
    if isinstance(value,dict):return {k:canonical(v) for k,v in sorted(value.items())}
    if isinstance(value,list):return [canonical(v) for v in value]
    if isinstance(value,float) and value.is_integer():return int(value)
    return value

def digest(value):return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def calls(message):
    result=[]
    for c in message.get('tool_calls',[]):
        f=c['function'];a=f['arguments'];a=json.loads(a) if isinstance(a,str) else a
        result.append({'name':f['name'],'arguments':a})
    return result

def response_keys(row):
    """Source geometry + request + preceding edit calls + current target.

    Ignore row IDs, call IDs, observation text, system text, and catalog/query
    calls in prior history. Retain preceding edits to distinguish the same
    instruction at a different state. Changed numeric targets remain new.
    """
    task={'source_sha256':row['source_sha256'],'prompt':' '.join(row['prompt'].split())}
    history=[]
    for i,m in enumerate(row['messages']):
        if m['role']!='assistant':continue
        cc=calls(m)
        target={'calls':cc} if cc else {'report':m.get('content','')}
        yield row['id']+':'+str(i),digest({'task':task,'prior_edits':history,'target':target})
        history.extend(c for c in cc if c['name'] not in READ_ONLY)

def filter_order(order,step,keys,historical_keys):
    if not 0<=step<=len(order):raise ValueError('Invalid checkpoint step')
    if len({x['id'] for x in order})!=len(order):raise ValueError('Duplicate response ID in input order')
    if set(x['id'] for x in order)-keys.keys():raise ValueError('Missing canonical response keys')
    seen=set(historical_keys);prefix=order[:step];seen.update(keys[x['id']] for x in prefix)
    keep=[];excluded=[]
    for row in order[step:]:
        key=keys[row['id']]
        if key in seen:excluded.append(row['id'])
        else:keep.append(row);seen.add(key)
    return prefix+keep,excluded

def apply_policy(order,path,cache_sha):
    policy=json.loads(Path(path).read_text())
    if not policy.get('ready') or policy['cache_manifest_sha256']!=cache_sha:raise ValueError('Exclusion policy/cache mismatch')
    if policy['source_order_sha256']!=digest([{k:r[k] for k in ('id','tool','group','cache_index')} for r in order]):raise ValueError('Input training order changed')
    excluded=set(policy['excluded_response_ids']);step=policy['checkpoint_step']
    if excluded & {r['id'] for r in order[:step]}:raise ValueError('Cannot erase committed optimizer history')
    if not excluded <= {r['id'] for r in order[step:]}:raise ValueError('Unknown exclusion IDs')
    filtered=order[:step]+[r for r in order[step:] if r['id'] not in excluded]
    if digest([r['id'] for r in filtered])!=policy['filtered_order_sha256']:raise ValueError('Filtered curriculum changed')
    if len(filtered)!=policy['target_responses']:raise ValueError('Wrong filtered response count')
    return filtered
