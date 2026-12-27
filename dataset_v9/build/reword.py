"""Give about 55% of the kept single-target delete / press-pull rows an ID-free, geometry-checked description."""
from core import *
import multiprocessing as mp
def one(r):
    d=json.load(open(r['path']));ids=re.findall(r'(?<![A-Za-z0-9])[HRPBF]\d+(?!\w)',d['prompt']);rng=random.Random('w'+r['id'])
    if len(ids)!=1 or rng.random()>.75:return r['id'],None
    try:
        t=Task(d['source'],rng);f=t.first[ids[0]]
        for _ in range(12):
            t.modes=[]
            if f.kind=='face':
                if f.params['surface']!='plane' or max(abs(f.key['n']))<1-1e-9:return r['id'],None
                s=t.face_name(f)
            elif f.kind in('hole','boss','pocket','fillet'):s=t.feat_name(f)
            else:return r['id'],None
            if t.modes==['desc']:break
        else:return r['id'],None
    except Exception:return r['id'],None
    p=re.sub(r'(?:the )?(?:(?:planar |flat |cylindrical |round |selected )*(?:face|hole|boss|pocket|fillet|surface|feature) )?'+ids[0]+r'(?!\w)',lambda m:s,d['prompt'],count=1,flags=re.I)
    return r['id'],cap(p) if p!=d['prompt'] and ids[0] not in p else None
if __name__=='__main__':
    K=[r for r in json.load(open('kept.json')) if r['part'] in 'DP']
    with mp.Pool(14) as p:res=dict(p.imap_unordered(one,K,chunksize=20))
    json.dump({k:v for k,v in res.items() if v},open('reworded.json','w'),indent=0);print(len(K),sum(v is not None for v in res.values()))
