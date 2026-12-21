from pathlib import Path
import os
from inputs import model,read,out
from restore import sha
spec=read(out/'base.json')
def missing():
    return [k for k,n in spec['files'].items() if not (model/k).is_file() or (model/k).stat().st_size!=n]
if missing():
    if os.environ.get('BASE_MODEL'):raise RuntimeError(f'Incomplete BASE_MODEL: {missing()}')
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=spec['repo_id'], revision=spec['revision'],local_dir=model,
                      allow_patterns=list(spec['files']),max_workers=4)
if missing():raise RuntimeError(missing())
for k,h in spec['sha256'].items():
    if sha(model/k)!=h:raise ValueError('Wrong base model file: '+k)
print('Verified base model:',model)
