"""python gen.py <jobs.jsonl> <log> <workers> <seconds>  -> records/<id>/{before.step,before_4views.png,record.json}"""
from core import *
import actions,time,signal,shutil,multiprocessing as mp,tempfile
sys.path.insert(0,str(base/'v8_en2'))
A=actions.A;sha=lambda b:hashlib.sha256(b).hexdigest()
deny={k:set(v) for k,v in json.load(open(base/'v8_full/excluded.json')).items()}
class TO(BaseException):pass
def reserved(names):
    """Action pairs never shown in training. They are only used in the held-out validation set."""
    n=sorted(set(names));return any(int(hashlib.sha256(f'{a}+{b}'.encode()).hexdigest()[:8],16)%14==0 for i,a in enumerate(n) for b in n[i+1:])
def compose(rng,tx):
    if len(tx)==1:
        s=cap(tx[0]);return (rng.choice(['','','','','Please ']) and 'Please '+tx[0] or s)+'.'
    k=rng.random()
    if k<.3:s=' '.join(f'{i+1}) {cap(x)}.' for i,x in enumerate(tx));return rng.choice(['','Make these edits in order: ','Apply the following changes: '])+s
    if k<.65:return '. '.join([cap(tx[0])]+[rng.choice(['Then ','Next, ','After that, ']) +x for x in tx[1:-1]]+[rng.choice(['Finally, ','Then ']) +tx[-1]])+'.'
    if k<.85 and len(tx)==2:return cap(tx[0])+rng.choice([', and then ',', then '])+tx[1]+'.'
    return ' '.join(cap(x)+'.' for x in tx)
def make(job):
    rng=random.Random(job['id']);x=json.load(open(job['path']));f=out/job.get('dir','records')/job['id'];f.mkdir(parents=True,exist_ok=True);p=f/'before.step'
    m=R.EditSession(x['source'],verify_operations=False).model;size=float(max(m.bbox[1]-m.bbox[0]));k=rng.choice([20,30,40,50,60,80,100,120,150,200])/size
    cad.save_step(transform(m.shape,[0]*3,[0]*3,[0,0,1],0,[k]*3),p);raw=p.read_bytes();a_,b_=raw.find(b'DATA;'),raw.rfind(b'ENDSEC;');need(not {sha(raw),sha(raw[a_:b_])}&deny['hashes'],'deny')
    t=Task(p,rng);mode=job['mode'];n=job['n'];names=[];fails=collections.Counter();kinds={q.kind for q in t.first.values()}
    w={a:v[1]*(1.7 if a in('resize_hole','move_hole','hole_to_bore') and 'hole' in kinds or a in('shaft_groove','boss_diameter') and 'boss' in kinds or a=='refillet' and 'fillet' in kinds else 1) for a,v in A.items()}
    focus=('resize_hole','move_hole','hole_to_bore','fill','refillet','boss_diameter','shaft_groove','edge')
    if job.get('focus'):w={q:v*(12 if q in focus else 1)*(3 if q in('move_hole','boss_diameter','refillet') else 1) for q,v in w.items()}
    for step in range(n):
        t.multi=step>0
        for _ in range(22 if job.get('focus') else 14):
            last=step==n-1;c=[a for a in A if a not in names and (last or not A[a][3]) and not(a=='report' and n==1)]
            if n>1 and last and rng.random()<.5:c=[a for a in c if A[a][3]] or c
            a=rng.choices(c,[w[q] for q in c])[0]
            if mode in('train','seen') and reserved(names+[a]):continue
            if mode=='combo' and last and not reserved(names+[a]):continue
            z=t.snap()
            try:
                A[a][0](t);need(compare(t.s.model,t.g.model),'MISMATCH')
                need(cad.is_valid(t.s.model.shape),'invalid');names.append(a);break
            except TO:raise
            except Exception as e:fails[a+':'+(str(e)[:40] if isinstance(e,Skip) else type(e).__name__)]+=1
            t.back(z)
        else:raise Skip('no action '+str(dict(fails.most_common(3))))
    plan=dict(steps=t.steps);validate_plan(plan,defs);need(not {q['tool'] for q in t.steps}-{d['name'] for d in defs},'tools');prompt=re.sub(r'\ba (?=(?:8|11(?!\d)|18(?!\d)|L-|octagonal|R\d|M\d))','an ',compose(rng,t.text))
    if rng.random()<.12:prompt=rng.choice(['Dimensions are in mm. ','All units are millimeters. ','Units: mm. '])+prompt
    need(not re.search('[가-힣{}|]',prompt),'text');need(prompt not in deny['prompts'],'deny')
    # fresh replay of the finished plan against the reference file
    ref=f/'reference.step';tmp=f/'after.step';cad.save_step(t.g.model.shape,ref);s=R.EditSession(p,verify_operations=False);before=s.model.summary()
    r=execute_plan(plan,ToolRunner(s,tmp),defs);need(r['ok'],'replay');s.export(tmp);score=R.check_files(tmp,ref);need(score['ok'],'score '+','.join(names)+' '+str(score)[:300])
    o=R.EditSession(p,verify_operations=False);ctx,png=R.encode_step_input(o,prompt)
    need(sha(json.dumps(before,sort_keys=True).encode()) not in deny['models'] and sha(png) not in deny['images'],'deny');(f/'before_4views.png').write_bytes(png)
    rec=dict(id=job['id'],split='train' if mode=='train' else 'validation',group=x['group'],source=str(p),source_sha256=sha(raw),pair=job['id'],provenance='v9_'+x['provenance'],reference=str(ref),reference_sha256=sha(ref.read_bytes()),prompt=prompt,plan=plan,model_before=before,encoder_before=ctx,geometry_score=score,kind='N',prompt_origin='v9_actions',primitive_plan=plan,language='en',actions=names,target_reference=t.modes,independent_reference=t.indep,scale_from_source=k,base_record=x['id'],thread_check=[getattr(t,'thread',0),getattr(t,'spec',0)] if 'tapped' in names else None)
    b=json.dumps(rec,ensure_ascii=False).encode();(f/'record.json').write_bytes(b);tmp.unlink();return names
def work(job):
    def h(*_):raise TO()
    signal.signal(signal.SIGALRM,h);signal.alarm(75);t0=time.time();f=out/job.get('dir','records')/job['id']
    try:r=dict(id=job['id'],ok=True,actions=make(job))
    except TO:r=dict(id=job['id'],ok=False,why='timeout')
    except Exception as e:r=dict(id=job['id'],ok=False,why=(type(e).__name__+' '+str(e))[:300])
    signal.alarm(0);r['t']=round(time.time()-t0,1)
    if not r['ok'] and f.exists() and f.parent.parent==out:shutil.rmtree(f)
    return r
if __name__=='__main__':
    log=P(sys.argv[2]);done={json.loads(l)['id'] for l in log.open()} if log.exists() else set();jobs=[j for j in map(json.loads,open(sys.argv[1])) if j['id'] not in done];end=time.time()+float(sys.argv[4]);n=0
    print('todo',len(jobs),flush=True)
    with mp.get_context('fork').Pool(int(sys.argv[3]),maxtasksperchild=25) as pool,log.open('a',buffering=1) as o:
        for r in pool.imap_unordered(work,jobs):
            o.write(json.dumps(r)+'\n');n+=1
            if n%200==0:print(n,round(end-time.time()),flush=True)
            if time.time()>end or shutil.disk_usage(out).free<8e9:print('STOP',flush=True);pool.terminate();break
    print('finished',n,flush=True)
