"""Export a verified v8_full source directory without machine-local paths."""
from pathlib import Path
import sys,os,io,tarfile,json,hashlib,shutil,concurrent.futures
root=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(x):return (json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def export(stage):
 src=Path(sys.argv[1]).resolve();name=f'stage{stage}'
 m=(src/(name+'.manifest.jsonl')).read_bytes()
 assert sha(m)==json.loads((src/'verified.json').read_bytes())['manifest_sha256'][name+'.manifest.jsonl']
 folder=root/'payload';folder.mkdir(exist_ok=True)
 tmp=folder/(name+'.part');dest=folder/(name+'.tar.gz')
 def put(path,b):
  info=tarfile.TarInfo(path);info.size=len(b);tar.addfile(info,io.BytesIO(b))
 rows=[]
 with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
  for line in m.splitlines():
   r=json.loads(line);p=Path(r['path']);b=p.read_bytes();png=(p.parent/'before_4views.png').read_bytes()
   assert sha(b)==r['sha256'] and sha(png)==r['png_sha256']
   x=json.loads(b);assert x['geometry_score']['ok'] and x['id']==r['id']
   for key in ['source','reference']:x.pop(key)
   b=encode(x)
   assert not any(t in b for t in [b'/workspace/',b'/root/',b'/home/',b'/tmp/',b'ghp_',b'github_pat_'])
   prefix='records/'+x['id']+'/'
   r.update(path=prefix+'record.json',sha256=sha(b))
   put(r['path'],b);put(prefix+'before_4views.png',png);rows.append(r)
  put(name+'.manifest.jsonl',b''.join(map(encode,rows)))
 tmp.replace(dest);print(name,len(rows),dest.stat().st_size,flush=True)
 return rows
if __name__=='__main__':
 src=Path(sys.argv[1]).resolve()
 with concurrent.futures.ProcessPoolExecutor(2) as pool:a,b=pool.map(export,[1,2])
 ids={r['id']:r for r in a+b};assert len(ids)==20000
 ext=(src/'extension.manifest.jsonl').read_bytes()
 assert sha(ext)==json.loads((src/'verified.json').read_bytes())['manifest_sha256']['extension.manifest.jsonl']
 with (root/'extension.ids').open('w') as f:
  for x in map(json.loads,ext.splitlines()):print(x['id'],file=f)
 for name in ['stage1_definitions.json','stage2_definitions.json','stage2_tools.json','stage2_system.txt','macro_bindings.json','tool_balance.csv','ratio.csv','replay_check.json']:
  shutil.copyfile(src/name,root/name)
 sys.path.insert(0,str(src));import inputs
 (root/'stage1_system.txt').write_text(inputs.system)
 (root/'stage1_tools.json').write_bytes(encode(inputs.tools))
 stats=json.loads((src/'verified.json').read_bytes());stats.pop('manifest_sha256')
 (root/'stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
