import json,random,collections,hashlib,os,re,sys
from pathlib import Path as P
sys.path[:0]=[str(P('../v4').resolve())]
exec(open('../v4/mine.py').read().split('def blocks(plan):')[0].split('defs=json')[0].replace('from select_s1 import *','').replace('import sys,copy','').split('sys.path.insert')[0])
src=open('../v4/mine.py').read();exec(src[src.index('def blocks('):src.index('def mine():')])      # pattern, pack, expand, canonical
sys.path.insert(0,str(P('../v8_en2').resolve()))
from phrase import phrase
rng=random.Random(20261227);out=P('.').resolve();sha=lambda b:hashlib.sha256(b).hexdigest();H=re.compile('[가-힣ㄱ-ㅎㅏ-ㅣ]')
macros=json.load(open('macro_bindings.json'));names={json.dumps(b,sort_keys=True):n for n,b in macros.items()}
deny={k:set(v) for k,v in json.load(open('../v8_full/excluded.json')).items()}
def compact(plan):
    s=plan['steps'];o=[];i=0
    while i<len(s):
        for L in (5,4,3,2):
            b=s[i:i+L]
            if len(b)==L and b[-1]['tool']=='boolean_bodies':
                k=pattern(b);n=k and names.get(k)
                if n:o.append(pack(b,n,json.loads(k)));i+=L;break
        else:o.append(s[i]);i+=1
    q=dict(steps=o)
    try:return q if canonical(expand(q,macros))==canonical(plan) else plan
    except Exception:return plan
tools=lambda p:tuple(s['tool'] for s in p['steps'])
stage_of={};
for k in (1,2):
    for l in open(f'../v8_en2/stage{k}.manifest.jsonl'):stage_of[json.loads(l)['id']]=k
W=json.load(open('reworded.json'));rows=[]          # (part, folder of source record, new prompt or None, forced stage)
def add(part,path,prompt=None,stage=None):
    d=json.load(open(path));prim=d.get('primitive_plan') or d['plan']
    if prompt:d['prompt']=prompt
    rows.append(dict(part=part,path=path,d=d,prim=prim,seq=tools(prim),stage=stage))
for r in json.load(open('kept.json')):
    d=json.load(open(r['path']));pair=tools(d['plan'])
    add(r['part'],r['path'],W.get(r['id']),stage_of[r['id']] if any(t in macros for t in pair) else None)
old8={r['d']['id'] for r in rows}
for p in sorted(P('s8/records').glob('*/record.json')):
    if p.parent.name not in old8:add('S8',str(p))
C=collections.Counter(t for r in rows for t in set(r['seq']))
for r in map(json.loads,open('gen.log')):
    if r['ok'] and r['id'][0]=='N' and int(r['id'][-1])<8:C.update(set(tools(json.load(open(f"records/{r['id']}/record.json"))['plan'])))
U=json.load(open('v4_unused.json'));rng.shuffle(U);seen=set();TARGET=90
allp=[t['name'] for t in json.load(open('stage1_definitions.json'))]
for t in sorted(allp,key=lambda t:C[t]):
    for u in U:
        if C[t]>=TARGET:break
        if t in u[4] and u[1] not in seen and u[2] not in seen:
            path=u[0]+'/record.json';d=json.load(open(path))
            if d['source_sha256'] in deny['hashes'] or d['group'] in deny['groups'] or sha(json.dumps(d['model_before'],sort_keys=True).encode()) in deny['models']:continue
            seen|={u[1],u[2]};add('V4',path);C.update(set(rows[-1]['seq']))
have=len(rows);N=[json.loads(l) for l in open('gen.log')];N=[r['id'] for r in N if r['ok'] and r['id'][0]=='N' and ('F' in r['id'] or 'move_hole' not in r['actions'])];rng.shuffle(N);N.sort(key=lambda i:'F' not in i);need=20000-have
print('kept',have,collections.Counter(r['part'] for r in rows),'new needed',need,'available',len(N));assert len(N)>=need
# cap any single tool sequence of the new tasks at 4% of the dataset
k=collections.Counter();used=0
for i in N:
    if used==need:break
    p=f'records/{i}/record.json';d=json.load(open(p));s=tools(d['plan'])
    if k[s]>=800:continue
    k[s]+=1;used+=1;add('N',p)
assert used==need
# stage 2 also gets macro calls, and gets the same mix of tasks as stage 1
rng.shuffle(rows)
for r in rows:
    p=r['d']['plan'];r['mac']=p if any(t in macros for t in tools(p)) else compact(r['prim'])
    if r['mac'] is p:assert canonical(expand(p,macros))==canonical(r['prim']) or 'thread' in r['seq'],r['path']
two=[r for r in rows if r['stage']==2];rest=[r for r in rows if r['stage']!=2]
mc=collections.Counter(t for r in two for t in set(tools(r['mac'])) if t in macros);print('macros from kept rows',len(mc))
byt=sorted(rest,key=lambda r:-sum(mc[t]<60 for t in set(tools(r['mac'])) if t in macros));lead=[]
for r in byt:                         # rare macros first
    q=[t for t in set(tools(r['mac'])) if t in macros and mc[t]<60]
    if q:mc.update(set(t for t in tools(r['mac']) if t in macros));lead.append(r)
ids={id(r) for r in lead};rest=[r for r in rest if id(r) not in ids];n2=8000-len(two)-len(lead);assert n2>0
st={2:two+lead+rest[:n2],1:rest[n2:]};assert len(st[1])==12000
miss2={t for t in macros if not any(t in tools(r['mac']) for r in st[2])};assert not miss2,miss2
missing=set(allp)-{t for r in st[1] for t in r['seq']};assert not missing,missing
manifest={}
for s,R in st.items():
    rng.shuffle(R);L=[]
    for r in R:
        d=dict(r['d']);old=P(r['path']);rid=d['id'] if r['part'] not in('V4',) else 'V4_'+sha(d['id'].encode())[:20]
        if H.search(d['prompt']):
            kinds={e['id']:e['kind'] for q in ('features','faces') for e in d['model_before'][q]};d['prompt']=phrase(d['prompt'],rid,kinds)
        d.update(id=rid,plan=r['mac'] if s==2 else r['prim'],primitive_plan=r['prim'],language='en',v9_part=r['part'],split='train');d.setdefault('kind','S');d.pop('model_after',None);d.pop('review',None)
        b=json.dumps(d,ensure_ascii=False).encode();assert not H.search(b.decode()),rid
        f=out/'data'/rid;f.mkdir(parents=True,exist_ok=False);(f/'record.json').write_bytes(b);os.link((old.parent/'before_4views.png').resolve(),f/'before_4views.png')
        L.append(dict(id=rid,path=str(f/'record.json'),source=d['provenance'],group=d['group'],sha256=sha(b),png_sha256=sha((f/'before_4views.png').read_bytes()),kind=d['kind'],part=r['part']))
    open(f'stage{s}.untokenized.jsonl','w').write(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in L));print('stage',s,len(L),collections.Counter(x['part'] for x in L))
V=[]
for p in sorted(P('heldout').glob('*/record.json')):
    d=json.load(open(p));V.append(dict(id=d['id'],path=str(p.resolve()),group=d['group'],sha256=sha(p.read_bytes()),png_sha256=sha((p.parent/'before_4views.png').read_bytes()),kind='N',part='combo' if d['split']=='validation' and len(set(d['actions']))>1 and int(d['id'][2:])%2==0 else 'seen',actions=d['actions']))
open('heldout.untokenized.jsonl','w').write(''.join(json.dumps(x)+'\n' for x in V));print('heldout',len(V),collections.Counter(v['part'] for v in V))
