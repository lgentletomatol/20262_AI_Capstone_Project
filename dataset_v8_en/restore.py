"""Join the English text with the images in ../dataset_v8 and verify every file. Python 3.10+, standard library only."""
import argparse,collections,hashlib,json,re,shutil,sys,tarfile
from pathlib import Path
root=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def check(ok,message):
 if not ok:raise ValueError(message)
def archive(p):
 if not p.is_file() or p.stat().st_size<100000:sys.exit(f'{p} is missing or is a Git LFS pointer. Run git lfs pull first (see README).')
 return tarfile.open(p,'r|gz')
def restore(out):
 def save(path,b):
  if out:
   d=out/path;d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes(b)
 files={};man={};tools={}
 with archive(root/'payload/text.tar.gz') as tar:
  for item in tar:
   path=item.name;check(item.isfile() and path not in files and re.fullmatch(r'(records|validation)/[A-Za-z0-9_-]+/(record\.json|before_4views\.png)|(stage1|stage2|validation30)\.manifest\.jsonl',path),path)
   b=tar.extractfile(item).read();files[path]=sha(b);save(path,b)
   if path.endswith('.jsonl'):man[path.split('.')[0]]=list(map(json.loads,b.splitlines()))
   elif path.endswith('.json'):
    x=json.loads(b);check(x['language']=='en' and not re.search('[가-힣]',b.decode()),path)
    if path.startswith('records/'):tools[x['id']]=[s['tool'] for s in x['plan']['steps']]
 check({k:len(v) for k,v in man.items()}=={'stage1':12000,'stage2':8000,'validation30':30},'counts')
 for stage in ('stage1','stage2'):
  need={r['path'].replace('record.json','before_4views.png'):r['png_sha256'] for r in man[stage]}
  with archive(root.parent/'dataset_v8/payload'/(stage+'.tar.gz')) as tar:
   for item in tar:
    if item.name not in need:continue
    b=tar.extractfile(item).read();check(sha(b)==need.pop(item.name),item.name);save(item.name,b)
  check(not need,f'{stage}: {len(need)} images missing')
  valid={t['name'] for t in json.loads((root/(stage+'_definitions.json')).read_text())}
  check(all(set(tools[r['id']])<=valid for r in man[stage]),stage+' tools');print(stage,len(man[stage]),'records and images verified',flush=True)
 for rows in man.values():
  for r in rows:check(files[r['path']]==r['sha256'],r['id'])
 for r in man['validation30']:check(files[r['path'].replace('record.json','before_4views.png')]==r['png_sha256'],r['id'])
 index={r['id']:dict(r,catalog=k) for k,s in ((1,'stage1'),(2,'stage2')) for r in man[s]}
 ids=(root/'extension.ids').read_text().split();check(len(index)==20000 and len(set(ids))==10000 and set(ids)<=index.keys(),'ids')
 check(not {r['id'] for r in man['validation30']}&index.keys(),'validation overlap')
 save('extension.manifest.jsonl',''.join(json.dumps(index[i],ensure_ascii=False)+'\n' for i in ids).encode())
 print('Verified 20,000 English training records and 30 validation records')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');p.add_argument('--out',type=Path,default=root/'work');a=p.parse_args()
 if a.check_only:restore(None)
 else:
  if a.out.exists():sys.exit(f'{a.out} already exists. Use --check-only to verify the archives.')
  tmp=a.out.with_name(a.out.name+'.part')
  if tmp.exists():shutil.rmtree(tmp)
  restore(tmp);tmp.rename(a.out)
