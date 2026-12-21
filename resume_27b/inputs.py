import json,os
from pathlib import Path
from PIL import Image
out=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
model=Path(os.environ.get("BASE_MODEL",out/"base_model")).expanduser().resolve()
system=(out/'stage1_system.txt').read_text()
tools=read(out/'stage1_tools.json')
def sample(p):
 x=read(p)
 prompt=x['prompt']+'\nInitial model:\n'+json.dumps(x['model_before'],ensure_ascii=False)+'\nEncoder observations:\n'+json.dumps(x['encoder_before'],ensure_ascii=False)
 image=p.parent/'before_4views.png'
 msgs=[dict(role='system',content=system),dict(role='user',content=prompt),dict(role='user',content=[{'type':'image','image':str(image)}])]
 target=dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name='submit_plan',arguments=x['plan']))])
 return msgs,target,image
def tensors(proc,p):
 msgs,target,png=sample(p)
 def format_text(m,g):
  return proc.apply_chat_template(m,tools=tools,tokenize=False,add_generation_prompt=g,enable_thinking=True,reasoning_effort='medium')
 prefix=format_text(msgs,True);full=format_text(msgs+[target],False)
 if not full.startswith(prefix):raise ValueError(repr((prefix[-100:],full[len(prefix)-100:len(prefix)+110])))
 with Image.open(png) as img:
  inputs=proc(text=[prefix],images=[img.convert('RGB')],return_tensors='pt')
 import torch
 suffix=proc.tokenizer(full[len(prefix):],add_special_tokens=False,return_tensors='pt')['input_ids']
 assert proc.tokenizer.decode(suffix[0])==full[len(prefix):]
 n=inputs['input_ids'].size(-1)
 ids=torch.cat((inputs['input_ids'],suffix),dim=1)
 inputs['input_ids']=ids
 inputs['attention_mask']=torch.ones_like(ids)
 if 'mm_token_type_ids' in inputs:
  inputs['mm_token_type_ids']=torch.cat((inputs['mm_token_type_ids'],torch.zeros_like(suffix)),dim=1)
 assert inputs['pixel_values'].numel() and 'submit_plan' in proc.tokenizer.decode(ids[0,n:])
 labels=ids.clone();labels[:,:n]=-100
 inputs['labels']=labels
 return inputs
