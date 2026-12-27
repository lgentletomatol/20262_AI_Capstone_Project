"""Unpack and verify the v9 dataset. Python 3.10+, standard library only."""
import argparse,hashlib,json,re,shutil,sys,tarfile
from pathlib import Path
root=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def check(ok,message):
 if not ok:raise ValueError(message)
def restore(out):
 files={};man={};tools={}
 for name in ('stage1','stage2','validation'):
  p=root/f'payload/{name}.tar.gz'
  if not p.is_file() or p.stat().st_size<100000:sys.exit(f'{p} is missing or is a Git LFS pointer. Run git lfs pull first (see README).')
  with tarfile.open(p,'r|gz') as tar:
   for item in tar:
    path=item.name;check(item.isfile() and path not in files and re.fullmatch(r'(records|heldout|validation)/[A-Za-z0-9_-]+/(record\.json|before_4views\.png)|(stage1|stage2|heldout|validation30)\.manifest\.jsonl',path),path)
    b=tar.extractfile(item).read();files[path]=sha(b)
    if out:d=out/path;d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes(b)
    if path.endswith('.jsonl'):man[path.split('.')[0]]=list(map(json.loads,b.splitlines()))
    elif path.endswith('.json'):
     x=json.loads(b);check(x['language']=='en' and not re.search('[가-힣]',b.decode()),path);tools[x['id']]=[s['tool'] for s in x['plan']['steps']]
  print(name,'unpacked' if out else 'read',flush=True)
 check({k:len(v) for k,v in man.items()}=={'stage1':12000,'stage2':8000,'heldout':277,'validation30':30},'counts')
 for m,rows in man.items():
  valid={t['name'] for t in json.loads((root/(('stage2' if m=='stage2' else 'stage1')+'_definitions.json')).read_text())}
  for r in rows:
   check(files[r['path']]==r['sha256'] and files[r['path'].replace('record.json','before_4views.png')]==r['png_sha256'],r['id']);check(set(tools[r['id']])<=valid,r['id']+' tools')
 train={r['group'] for s in ('stage1','stage2') for r in man[s]};check(not any(r['group'] in train for s in ('heldout','validation30') for r in man[s]),'group overlap')
 check(len(files)==2*20307+4,'files');print('Verified 20,000 training, 277 held-out and 30 validation records')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');p.add_argument('--out',type=Path,default=root/'work');a=p.parse_args()
 if a.check_only:restore(None)
 else:
  if a.out.exists():sys.exit(f'{a.out} already exists. Use --check-only to verify the archives.')
  tmp=a.out.with_name(a.out.name+'.part')
  if tmp.exists():shutil.rmtree(tmp)
  restore(tmp);tmp.rename(a.out)
