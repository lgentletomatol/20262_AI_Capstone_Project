"""Export the English records without images or machine-local paths. Usage: pack.py <v8_en2 directory>"""
from pathlib import Path
import sys,io,tarfile,json,hashlib
root=Path(__file__).resolve().parent;src=Path(sys.argv[1]).resolve()
sha=lambda b:hashlib.sha256(b).hexdigest()
encode=lambda x:(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode()
tmp=root/'payload/text.part'
with tarfile.open(tmp,'w:gz',compresslevel=9) as tar:
 def put(path,b):
  info=tarfile.TarInfo(path);info.size=len(b);tar.addfile(info,io.BytesIO(b))
 groups=[('stage1',list(map(json.loads,(src/'stage1.manifest.jsonl').open()))),('stage2',list(map(json.loads,(src/'stage2.manifest.jsonl').open()))),('validation30',json.loads((src/'validation30.json').read_text()))]
 for name,rows in groups:
  out=[];top='validation' if name=='validation30' else 'records'
  for r in rows:
   p=Path(r['path']);raw=p.read_bytes();png=(p.parent/'before_4views.png').read_bytes()
   assert sha(raw)==r['sha256'] and sha(png)==r['png_sha256']
   x=json.loads(raw);assert x['id']==r['id'] and x['language']=='en' and x['geometry_score']['ok']
   for key in ('source','reference','source_record_sha256'):x.pop(key,None)
   b=encode(x);assert not any(t in b for t in [b'/workspace/',b'/root/',b'/home/',b'/tmp/',b'ghp_',b'github_pat_'])
   r={k:v for k,v in r.items() if not str(v).startswith('/')}
   r.update(path=f"{top}/{x['id']}/record.json",sha256=sha(b));put(r['path'],b);out.append(r)
   if top=='validation':put(f"{top}/{x['id']}/before_4views.png",png)
  put(name+'.manifest.jsonl',b''.join(map(encode,out)));print(name,len(out))
tmp.replace(root/'payload/text.tar.gz')
sys.path.insert(0,str(src));import inputs  # needs Pillow
(root/'stage1_system.txt').write_text(inputs.system);(root/'stage1_tools.json').write_bytes(encode(inputs.tools))
