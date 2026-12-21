"""Restore once, never overwrite a live or previously updated checkpoint."""
import hashlib, json, os, shutil, tarfile, tempfile
from pathlib import Path

here=Path(__file__).resolve().parent
work=here/'work'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20), b''):h.update(b)
    return h.hexdigest()

def restore():
    if work.exists():
        if not (work/'train27/latest.json').is_file():
            raise RuntimeError('Existing work directory is incomplete. Move it aside before unpacking again.')
        return
    if shutil.disk_usage(here).free < 10*2**30:raise RuntimeError('Need at least 10 GiB free to restore and train.')
    with tempfile.TemporaryDirectory(dir=here,prefix='.restore-') as tmp:
        out=Path(tmp)/'unpacked'
        for name,digest in json.loads((here/'payload.json').read_text()).items():
            src=here/'payload'/name
            if not src.is_file() or sha(src)!=digest:
                raise ValueError(f'{name}: missing or corrupt. Run git lfs pull from the repository root.')
            print('Restoring',name,flush=True)
            with tarfile.open(src,'r:gz') as tar:
                for item in tar:
                    if not (item.isfile() or item.isdir()):raise ValueError(item.name)
                    tar.extract(item,out,filter='data')
        if not (out/'train27/latest.json').is_file():raise ValueError('No checkpoint')
        out.rename(work)
if __name__=='__main__':restore()
