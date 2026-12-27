"""Export the v9 records and images without machine-local paths. Usage: pack.py <v9 directory>"""
from pathlib import Path
import sys,io,tarfile,json,hashlib,concurrent.futures
root=Path(__file__).resolve().parent;src=Path(sys.argv[1]).resolve()
sha=lambda b:hashlib.sha256(b).hexdigest()
encode=lambda x:(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def export(job):
 name,groups=job;tmp=root/f'payload/{name}.part'
 with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
  def put(path,b):
   info=tarfile.TarInfo(path);info.size=len(b);tar.addfile(info,io.BytesIO(b))
  for m,top in groups:
   f=src/(m+'.manifest.jsonl');rows=list(map(json.loads,f.open())) if f.exists() else json.loads((src/(m+'.json')).read_text());out=[]
   for r in rows:
    p=Path(r['path']);raw=p.read_bytes();png=(p.parent/'before_4views.png').read_bytes()
    assert sha(raw)==r['sha256'] and sha(png)==r['png_sha256'],r['id']
    x=json.loads(raw);assert x['id']==r['id'] and x['language']=='en' and x['geometry_score']['ok']
    for key in ('source','reference','source_record_sha256','split_source'):x.pop(key,None)
    b=encode(x);assert not any(t in b for t in [b'/workspace/',b'/root/',b'/home/',b'/tmp/',b'ghp_',b'github_pat_']),r['id']
    r={k:v for k,v in r.items() if not str(v).startswith('/')};r.update(path=f"{top}/{x['id']}/record.json",sha256=sha(b))
    put(r['path'],b);put(f"{top}/{x['id']}/before_4views.png",png);out.append(r)
   put(m+'.manifest.jsonl',b''.join(map(encode,out)));print(m,len(out),flush=True)
 tmp.replace(root/f'payload/{name}.tar.gz')
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(3) as pool:list(pool.map(export,[('stage1',[('stage1','records')]),('stage2',[('stage2','records')]),('validation',[('heldout','heldout'),('validation30','validation')])]))
 sys.path.insert(0,str(src));import inputs  # needs Pillow
 (root/'stage1_system.txt').write_text(inputs.system);(root/'stage1_tools.json').write_bytes(encode(inputs.tools))
