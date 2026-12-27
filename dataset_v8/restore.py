"""Verify portable archives and optionally restore to work/ using Python 3.10+."""
import sys,tarfile,json,hashlib,re,collections,tempfile,argparse
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,message):
 if not ok:raise ValueError(message)
def sha(b):return hashlib.sha256(b).hexdigest()
def restore(out):
 index={};tools={};kinds=collections.Counter()
 for stage,count in [(1,12000),(2,8000)]:
  name=f'stage{stage}';manifest=name+'.manifest.jsonl'
  valid={t['name'] for t in json.loads((root/(name+'_definitions.json')).read_bytes())}
  files={};rows=[];seqs=set()
  with tarfile.open(root/'payload'/(name+'.tar.gz'),'r|gz') as tar:
   for item in tar:
    path=item.name
    check(item.isfile() and path not in files and (path==manifest or re.fullmatch(r'records/[A-Za-z0-9_-]+/(record.json|before_4views.png)',path)),path)
    b=tar.extractfile(item).read();files[path]=sha(b)
    if path==manifest:rows=list(map(json.loads,b.splitlines()))
    elif path.endswith('.json'):
     x=json.loads(b);ops=[s['tool'] for s in x['plan']['steps']]
     check(x['split']=='train' and x['geometry_score']['ok'] and ops and set(ops)<=valid and path=='records/'+x['id']+'/record.json',path)
     tools[x['id']]=ops;seqs.update(ops);kinds[x['kind']]+=1
    else:check(b.startswith(b'\x89PNG\r\n\x1a\n'),path)
    if out:
     dest=out/path;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(b)
  check(len(files)==2*count+1 and len(rows)==count,manifest)
  for r in rows:
   uid=r['id'];folder='records/'+uid+'/'
   check(uid not in index and r['path']==folder+'record.json' and files[r['path']]==r['sha256'] and files[folder+'before_4views.png']==r['png_sha256'],uid)
   index[uid]=dict(r,catalog=stage)
  if stage==1:check(seqs==valid,'Stage 1 coverage')
  print(name,count,len(seqs),'tools',flush=True)
 ids=(root/'extension.ids').read_text().splitlines()
 check(len(ids)==len(set(ids))==10000 and collections.Counter(index[i]['catalog'] for i in ids)=={1:6000,2:4000},'extension')
 check(kinds=={'B':14000,'G':4000,'S':2000},'sources')
 for group,n in [(index,12000),(ids,6000)]:
  check(sum(len(tools[i])==1 for i in group)==n and {t for i in group for t in tools[i]}==valid,'ratio or coverage')
 if out:
  with (out/'extension.manifest.jsonl').open('w') as f:
   for uid in ids:print(json.dumps(index[uid],ensure_ascii=False),file=f)
 print('Verified 20,000 records and 10,000 repeat selections')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');args=p.parse_args()
 if args.check_only:restore(None)
 else:
  target=root/'work'
  if target.exists():sys.exit('work/ already exists. Use --check-only to verify the archives.')
  with tempfile.TemporaryDirectory(dir=root) as tmp:
   out=Path(tmp)/'work';restore(out);out.rename(target)
