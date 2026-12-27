"""Pick which v8 rows to keep and write generation jobs."""
import json,random,collections,re
rng=random.Random(9);src='../v8_en2_off/'
R=[json.loads(l) for k in (1,2) for l in open(f'{src}stage{k}.manifest.jsonl')];seq={}
for r in R:r['seq']=tuple(s['tool'] for s in json.load(open(r['path'])).get('primitive_plan',{'steps':[]})['steps']) or tuple(s['tool'] for s in json.load(open(r['path']))['plan']['steps'])
rng.shuffle(R);keep=[];q=collections.defaultdict(list)
D=[r for r in R if r['seq']==('delete_faces',)];Pp=[r for r in R if r['seq']==('press_pull',)];S=[r for r in R if r['kind']=='S'];M=[r for r in R if r['kind']!='S' and len(r['seq'])>1]
for r in M:q[r['seq']].append(r)
m=[]
while len(m)<2000 and q:          # round-robin keeps rare sequences
    for k in list(q):
        m.append(q[k].pop())
        if not q[k]:del q[k]
m=m[:2000]
keep=[('D',r) for r in D[:2000]]+[('P',r) for r in Pp[:1600]]+[('S',r) for r in S]+[('M',r) for r in m]
json.dump([dict(r,part=a,seq=list(r['seq'])) for a,r in keep],open('kept.json','w'))
used={r['group'] for _,r in keep};free=[r for r in R if r['kind']!='S' and r['group'] not in used];g=set();parts=[]
for r in free:
    if r['group'] not in g:g.add(r['group']);parts.append(r)
val=parts[:420];tr=parts[420:];vg={r['group'] for r in val}
for r in R:      # second pass: parts already used by a kept v8 row, once each
    if r['kind']!='S' and r['group'] not in g:g.add(r['group']);tr.append(r)
print('keep',len(keep),'new groups',len(parts),'train jobs available',len(tr))
N=[1]*44+[2]*26+[3]*18+[4]*12
open('train.jobs','w').writelines(json.dumps(dict(id=f'N_{i:05}',path=r['path'],n=rng.choice(N),mode='train'))+'\n' for i,r in enumerate(tr))
open('val.jobs','w').writelines(json.dumps(dict(id=f'V_{i:04}',path=r['path'],n=rng.choice([1,2,3]) if i%2 else rng.choice([2,2,3]),mode='seen' if i%2 else 'combo',dir='heldout'))+'\n' for i,r in enumerate(val))
