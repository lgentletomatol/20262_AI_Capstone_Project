import json,collections,hashlib,re,os
sha=lambda b:hashlib.sha256(b).hexdigest();deny={k:set(v) for k,v in json.load(open('../v8_full/excluded.json')).items()}
def load(d,n):return [(r,json.load(open(r['path']))) for r in map(json.loads,open(f'{d}/{n}.manifest.jsonl'))]
def stat(name,X):
    seq=collections.Counter(tuple(s['tool'] for s in x['primitive_plan' if 'primitive_plan' in x else 'plan']['steps']) for _,x in X);n=len(X)
    T=collections.Counter(t for _,x in X for t in {s['tool'] for s in x['plan']['steps']}|{s['tool'] for s in x.get('primitive_plan',x['plan'])['steps']});L=collections.Counter(min(len(k),5)//2 if len(k)>1 else 0 for k in seq.elements())
    ln=[len(k) for k in seq.elements()];top=[c for _,c in seq.most_common()]
    ids=sum(bool(re.search(r'(?<![A-Za-z0-9])[HRPBFT]\d+(?![0-9A-Za-z])',x['prompt'])) for _,x in X)
    tpl=len({re.sub(r'-?\d+(?:\.\d+)?','#',x['prompt']) for _,x in X})
    print(f'{name}: rows {n} groups {len({r["group"] for r,_ in X})} sequences {len(seq)} top1 {top[0]/n:.3f} top2 {sum(top[:2])/n:.3f} top10 {sum(top[:10])/n:.3f} | steps 1:{sum(k==1 for k in ln)/n:.3f} 2-4:{sum(1<k<5 for k in ln)/n:.3f} 5+:{sum(k>4 for k in ln)/n:.3f} | with ID {ids/n:.3f} | wordings {tpl} | tools {len(T)} <50: {[(t,c) for t,c in T.items() if c<50]}')
    return seq
v8=load('../v8_en2_off','stage1')+load('../v8_en2_off','stage2');s1,s2=load('.','stage1'),load('.','stage2');H=load('.','heldout');X=s1+s2
stat('v8',v8);S=stat('v9',X);stat('v9 stage1',s1);stat('v9 stage2',s2);stat('heldout',H)
print('top',[(' '.join(k)[:70],c) for k,c in S.most_common(8)])
A=collections.Counter(a for _,x in X for a in x.get('actions',[]));print('actions',len(A),sorted(A.items(),key=lambda q:-q[1]))
bad=collections.Counter()
for r,x in X+H:
    b=open(r['path'],'rb').read();png=open(os.path.dirname(r['path'])+'/before_4views.png','rb').read()
    bad['record hash']+=sha(b)!=r['sha256'];bad['png hash']+=sha(png)!=r['png_sha256'];bad['hangul']+=bool(re.search('[가-힣]',b.decode()))
    bad['deny group']+=x['group'] in deny['groups'];bad['deny hash']+=x['source_sha256'] in deny['hashes'];bad['deny model']+=sha(json.dumps(x['model_before'],sort_keys=True).encode()) in deny['models'];bad['deny image']+=r['png_sha256'] in deny['images'];bad['deny prompt']+=x['prompt'] in deny['prompts']
    bad['braces']+=bool(re.search(r'[{}|]',x['prompt']) and x.get('kind')=='N')
print('problems',dict(bad))
g={r['group'] for r,_ in X};print('heldout groups in train',sum(r['group'] in g for r,_ in H),'dup id',len(X)-len({r['id'] for r,_ in X}),'dup task',len(X)-len({(r['png_sha256'],x['prompt']) for r,x in X}))
pr=lambda x:{tuple(sorted((a,b))) for i,a in enumerate(x.get('actions',[])) for b in x['actions'][i+1:]};tp=set().union(*(pr(x) for _,x in X));print('combo rows sharing every pair with train',sum(pr(x)<=tp for r,x in H if r['part']=='combo'),'of',sum(r['part']=='combo' for r,_ in H))
mm=collections.Counter(a for _,x in X for a in x.get('target_reference',[]));print('new task target wording',mm);print('independent reference',collections.Counter(x['independent_reference'] for _,x in X if 'independent_reference' in x))
