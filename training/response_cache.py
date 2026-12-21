"""Immutable, byte-bound response cache using the existing SFT tokenizer.

Each record retains its full context and exact response loss boundary. Only
train/validation are prepared; rejected long responses are explicitly listed.
"""
import argparse
from array import array
import hashlib
import json
import mmap
from pathlib import Path
import sys
import tempfile
import time

from training.train import examples
from training.load_model import BASE

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def bindings(data):
    paths = [data / 'manifest.json', data / 'train.jsonl', data / 'validation.jsonl',
             ROOT / 'training/train.py', ROOT / 'step_agent/tool_groups.py',
             Path(__file__), BASE / 'tokenizer.json', BASE / 'tokenizer_config.json',
             BASE / 'chat_template.jinja']
    return {str(path.resolve()): sha(path) for path in paths}


def supervised_ids(row):
    for i, message in enumerate(row['messages']):
        if message['role'] != 'assistant':
            continue
        calls = message.get('tool_calls')
        name = calls[0]['function']['name'] if calls else (
            'final_report' if message.get('content') else None)
        if name and name not in {'get_model', 'render_views', 'export_step', 'inspect_body'}:
            yield row['id'] + ':' + str(i)


def build(data, destination, max_tokens=24576, batch_rows=64):
    from transformers import AutoTokenizer
    from training.observation_consistency import validate
    from importlib.metadata import version
    data, destination = Path(data).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Cache already exists; verify it or use a new destination')
    validate(data)
    before = bindings(data)
    manifest = json.loads((data / 'manifest.json').read_text())
    preflight = json.loads((data / 'token_preflight.json').read_text())
    for split in ('train', 'validation'):
        path = data / (split + '.jsonl')
        if before[str(path)] != manifest['files'][path.name]:
            raise ValueError('Dataset bytes differ from the frozen manifest')
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + '.building.', dir=destination.parent))
    started = time.time()
    result = {'ready': False, 'max_tokens': max_tokens, 'bindings': before, 'splits': {},
              'tokenizer_versions': {p: version(p) for p in ('transformers', 'tokenizers')},
              'scope': 'Full-context assistant response cache; preparation is not optimization.'}
    try:
        for split in ('train', 'validation'):
            ids_seen, excluded = set(), []
            cases, tokens, count = 0, 0, 0
            token_path, index_path = staging / (split + '.bin'), staging / (split + '.jsonl')
            with token_path.open('wb') as binary, index_path.open('w') as index, (data / (split + '.jsonl')).open() as source:
                while True:
                    lines = []
                    for _ in range(batch_rows):
                        line = source.readline()
                        if not line:
                            break
                        lines.append(line)
                    if not lines:
                        break
                    rows = [json.loads(line) for line in lines]
                    cases += len(rows)
                    batch = staging / 'batch.jsonl'
                    batch.write_text(''.join(lines))
                    targets, skipped = examples(batch, tok, max_tokens)
                    expected = {ident for row in rows for ident in supervised_ids(row)}
                    accepted = {item['id'] for item in targets}
                    missing = expected - accepted
                    if len(missing) != skipped or accepted - expected or len(accepted) != len(targets):
                        raise ValueError('Response accounting mismatch')
                    excluded.extend(sorted(missing))
                    for item in targets:
                        if item['id'] in ids_seen:
                            raise ValueError('Duplicate response ID')
                        ids_seen.add(item['id'])
                        values = array('I', item.pop('ids'))
                        if values.itemsize != 4:
                            raise RuntimeError('uint32 token storage requires four-byte unsigned integers')
                        if sys.byteorder != 'little':
                            values.byteswap()
                        payload = values.tobytes()
                        item.update(offset=tokens, length=len(values),
                                    tokens_sha256=hashlib.sha256(payload).hexdigest())
                        binary.write(payload)
                        index.write(json.dumps(item, ensure_ascii=False) + '\n')
                        tokens += len(values)
                        count += 1
                    atomic(staging / 'progress.json', {'split': split, 'cases': cases,
                           'responses': count, 'tokens': tokens, 'pid': __import__('os').getpid(),
                           'elapsed_seconds': time.time() - started})
                    print(f'{split}: {cases} cases, {count} responses', flush=True)
            if cases != manifest['counts'][split] or count != preflight[split]['accepted_tool_turns'] or len(excluded) != preflight[split]['oversized_skipped']:
                raise ValueError('Cache counts differ from frozen token preflight')
            atomic(staging / (split + '.excluded.json'), {'response_ids': excluded,
                   'reason': 'Full context exceeds max_tokens; never truncated', 'max_tokens': max_tokens})
            result['splits'][split] = {'cases': cases, 'responses': count, 'tokens': tokens,
                                      'excluded_responses': len(excluded)}
        (staging / 'batch.jsonl').unlink()
        if before != bindings(data):
            raise ValueError('Inputs or tokenization implementation changed during preparation')
        result['files'] = {p.name: sha(p) for p in staging.iterdir()
                           if p.name != 'progress.json'}
        result.update(ready=True, elapsed_seconds=time.time() - started)
        atomic(staging / 'manifest.json', result)
        staging.rename(destination)
    except Exception as error:
        atomic(staging / 'failure.json', {'error': repr(error), 'ready': False})
        raise
    return result


class ResponseCache:
    def __init__(self, path, split):
        self.path = Path(path)
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        if not self.manifest['ready'] or split not in ('train', 'validation'):
            raise ValueError('Unready cache or unsupported split')
        for name in (split + '.bin', split + '.jsonl'):
            if sha(self.path / name) != self.manifest['files'][name]:
                raise ValueError('Cached response bytes changed: ' + name)
        self.records = [json.loads(line) for line in (self.path / (split + '.jsonl')).open()]
        self._file = (self.path / (split + '.bin')).open('rb')
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        payload = self._map[row['offset'] * 4:(row['offset'] + row['length']) * 4]
        if hashlib.sha256(payload).hexdigest() != row['tokens_sha256']:
            raise ValueError('Response token digest mismatch')
        values = array('I')
        values.frombytes(payload)
        if sys.byteorder != 'little':
            values.byteswap()
        return {**row, 'ids': values.tolist()}

    def close(self):
        self._map.close()
        self._file.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    build(a.data, a.out)
