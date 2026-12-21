from pathlib import Path
import hashlib,json
import inputs as data
root=data.out/'work'
spans=[(1,0,6000),(2,6000,10000),('extension',10000,15000)]
catalogs={1:(data.system,data.tools),2:((data.out/'stage2_system.txt').read_text(),data.read(data.out/'stage2_tools.json'))}
def filename(stage):
 return root/('extension.manifest.jsonl' if stage=='extension' else f'stage{stage}.manifest.jsonl')
def fingerprint(stage):
 h=hashlib.sha256(filename(stage).read_bytes()).hexdigest()
 for i in ([1,2] if stage=='extension' else [stage]):
  system,tools=catalogs[i]
  h+=system+json.dumps(tools)
 return hashlib.sha256(h.encode()).hexdigest()
def validate(state):
 for k,v in state['manifests'].items():
  assert fingerprint(int(k) if k.isdigit() else k)==v,'manifest or prompt changed: '+k
 if state['step']>=10000:assert {'1','2'}<=state['manifests'].keys()
def select(stage,row):
 data.system,data.tools=catalogs[row['catalog'] if stage=='extension' else stage]
if __name__=='__main__':
 last=data.read(root/'train27/latest.json')
 validate(data.read(root/'train27'/last['folder']/'state.json'))
 for stage,start,end in spans:
  rows=list(map(json.loads,filename(stage).open()))
  assert len(rows)==2*(end-start)
  for step in [start,end-1]:
   pair=rows[2*(step-start):2*(step-start+1)]
   assert len(pair)==2
   for r in pair:
    select(stage,r)
    assert (root/r['path']).is_file()
  print(stage,start+1,end,fingerprint(stage))
 assert spans[-1][-1]==15000
