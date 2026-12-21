"""Map audited CAD traces to a closed teacher catalog, preserving the source-part splits."""
import collections
import hashlib
import json
from pathlib import Path
import random
import re
from training.grouped_routes import ROOT,write_json
from step_agent.gallery_routes import PROGRAMS,BY_PATH,DEFS
from step_agent.codex_routes import SYSTEM as PREVIOUS,TOOLS as BASE_TOOLS
import copy

BASE=ROOT/'out/gallery_route_curriculum'
SOURCE=ROOT/'out/strict_successor_preview_v5'
IGNORE={'get_model','request_tool_group','export_step'}


def calls(row):
    return [(f['name'],json.loads(f['arguments']) if isinstance(f['arguments'],str) else f['arguments'])
            for m in row['messages'] for c in m.get('tool_calls',[]) for f in [c['function']] if f['name'] not in IGNORE]


def compact(row):
    obs=next((json.loads(m['content']) for m in row['messages'] if m['role']=='tool' and '"bbox"' in m['content'] and '"features"' in m['content']),{})
    features=[{k:v for k,v in item.items() if k in ('id','kind','diameter','radius','depth','entry_center','top_center','axis_out')} for item in obs.get('features',[])]
    faces=[[f.get(k) for k in ('id','surface','centroid','normal','area')] for f in obs.get('faces',[])]
    return json.dumps(dict(bbox=obs.get('bbox'),features=features,faces=faces),ensure_ascii=False,separators=(',',':'))


def main():
    BASE.mkdir(exist_ok=True)
    stats=collections.Counter();missing=collections.Counter();cards={};examples=[];seen=set()
    gate=json.loads((SOURCE/'program_gate.json').read_text())
    if not gate['passed'] or gate['failed_or_incomplete_ids']: raise ValueError('Corpus replay gate failed')
    for split in ('train','validation','test'):
        path=SOURCE/(split+'.jsonl');hasher=hashlib.sha256()
        with path.open('rb') as stream:
            for line in stream:
                hasher.update(line);r=json.loads(line);stats['scanned']+=1
                seq=calls(r);route=BY_PATH.get(tuple(n for n,a in seq))
                if not route or not r['verified']:
                    missing[r.get('family') or r['provenance']]+=1;continue
                if not all(Path(r[k]).is_file() for k in ('source','reference')):
                    missing['missing STEP']+=1;continue
                if re.search(r'\b(firearm|rifle|pistol|ammunition|gun barrel|detonator|warhead)\b',r['prompt'],re.I):
                    missing['outside industrial edit scope']+=1;continue
                params={};card=[]
                for i,(op,args) in enumerate(seq):
                    spec={}
                    for k,v in args.items():
                        name=k if len(seq)==1 else f'{k}_{i+1}'
                        spec[k]={'parameter':name};params[name]=v
                    card.append(spec)
                if route not in cards:
                    if split!='train': missing['no training schema']+=1;continue
                    cards[route]=card
                if card!=cards[route]: missing['variant argument schema']+=1;continue
                obs=compact(r)
                if len(obs)>12500: missing['observation exceeds training budget']+=1;continue
                prompt=r['prompt']
                # Pair-search prose can describe changes absent from the paired target.
                # Supply an explicit grounded editing instruction for these inverse-solved labels.
                if r['provenance']=='BrepEDIT240K':
                    a=seq[0][1]
                    if route=='heal_selected_faces': prompt=f"파일 A의 {', '.join(a['faces'])}를 제거하고 주변 면을 연장해 메워줘."
                    elif route=='offset_selected_faces': prompt=f"파일 A에서 {a.get('face',a.get('faces'))}에 {a['distance']} mm 프레스풀을 적용해줘."
                user=prompt+'\nFile A, measured STEP (mm): '+obs
                examples.append(dict(id=r['id'],split=split,group=r['group'],source=r['source'],reference=r['reference'],user=user,
                    provenance=r['provenance'],plan=dict(jobs=[dict(file_id='A',route=route,args=params)])))
                stats[split]+=1
        if hasher.hexdigest()!=gate['checked_files'][str(path)]:raise ValueError('Corpus digest mismatch')
    # Fold constant internal handles and other invariant bindings from training rows only.
    for route,card in cards.items():
        rows=[r for r in examples if r['plan']['jobs'][0]['route']==route]
        training=[r['plan']['jobs'][0]['args'] for r in rows if r['split']=='train']
        for fields in card:
            for k,spec in fields.items():
                key=spec['parameter'];value=training[0][key]
                if isinstance(value,str) and (value=='current' or re.fullmatch('[DSG][0-9]+',value)) and all(a[key]==value for a in training):
                    fields[k]={'value':value}
    valid=[]
    for row in examples:
        j=row['plan']['jobs'][0];params=j['args'];keep=True
        for i,fields in enumerate(cards[j['route']]):
            for k,spec in fields.items():
                if 'value' in spec:
                    name=k if len(cards[j['route']])==1 else f'{k}_{i+1}'
                    if params.pop(name)!=spec['value']:keep=False
        if keep:valid.append(row)
        else:missing['unseen internal binding']+=1
    cards_text={r:[s['parameter'] for f in c for s in f.values() if 'parameter' in s] for r,c in cards.items()}
    system=PREVIOUS+' Also select the appropriate imported-solid edit route for File A. Available named routes and input keys: '+json.dumps(cards_text,separators=(',',':'))
    tools=copy.deepcopy(BASE_TOOLS);jobs=tools[0]['function']['parameters']['properties']['jobs']['items']['oneOf']
    jobs.append(dict(type='object',required=['file_id','route','args'],properties=dict(file_id=dict(type='string'),route=dict(type='string',enum=sorted(cards)),args=dict(type='object')),additionalProperties=False))
    write_json(BASE/'catalog.json',dict(cards=cards,system=system,tools=tools))
    rng=random.Random(317)
    for split in ('train','validation','test'):
        rows=[r for r in valid if r['split']==split];rng.shuffle(rows)
        with (BASE/(split+'.jsonl')).open('w') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(BASE/'coverage.json',dict(scanned=stats['scanned'],selected=len(valid),splits=dict(collections.Counter(r['split'] for r in valid)),
            routes=dict(collections.Counter(r['plan']['jobs'][0]['route'] for r in valid)),excluded=dict(missing)))
if __name__=='__main__':main()
