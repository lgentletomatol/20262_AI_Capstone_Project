"""Offline check for LFS weights, notebook sources and the published benchmark."""
from pathlib import Path
import csv, hashlib, json

root = Path(__file__).resolve().parents[1]
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

meta = json.loads(next(root.glob('Fusion*14735.ipynb')).read_text(encoding='utf-8'))['metadata']['fusion_final']
assert meta['step'] == json.loads((root/'models/state.json').read_text())['step'] == 14735
assert len(meta['profile']['plan_tools']) == 128
assert sha(root/meta['adapter']/'adapter_model.safetensors') == 'f465db76b8559629945de29b02f366f14d051928519fe26c1c5fe3f9541c5802', 'Check git lfs pull'
for path, expected in meta['sha256'].items():
    assert sha(root/path) == expected, path
with (root/'evaluation/results_50.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==50 and sum(r['passed']=='True' for r in rows)==43
print('OK: adapter 14735, 128 tools, notebook sources, 50 benchmark records')
