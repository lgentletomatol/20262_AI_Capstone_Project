"""Resumable continuation excluding historically learned responses.

This is a new run format. It never edits or resumes old main-run optimizer files.
An initial adapter supplies weights only; deployment remains quality-gated.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import time

from training.response_cache import ResponseCache, atomic, sha

ROOT = Path(__file__).resolve().parents[1]


def implementation_digest():
    paths = [Path(__file__), ROOT / 'training/response_exclusion.py', ROOT / 'training/fast_runtime.py',
             ROOT / 'training/reference_forward_delta.py',
             ROOT / 'training/stride_offload.py',
             ROOT / 'training/response_cache.py', ROOT / 'training/train.py',
             ROOT / 'training/load_model.py', ROOT / 'training/long_context.py',
             ROOT / 'training/curriculum.py', ROOT / 'training/initialization_audit.py',
             ROOT / 'step_agent/tool_groups.py']
    return hashlib.sha256(json.dumps({str(p): sha(p) for p in paths}, sort_keys=True).encode()).hexdigest()


def exposure(order, step):
    if not 0 <= step <= len(order):
        raise ValueError('Checkpoint step exceeds full-pass order')
    ids = [row['id'] for row in order]
    if len(set(ids)) != len(ids):
        raise ValueError('Full pass requires unique response IDs')
    return {'optimized_responses': step, 'target_responses': len(ids),
            'unique_optimized_responses': len(set(ids[:step])),
            'optimized_id_order_sha256': hashlib.sha256(json.dumps(ids[:step]).encode()).hexdigest(),
            'full_accepted_response_pass_complete': False,
            'deduplicated_response_schedule_complete': step == len(ids),
            'scope': 'Preserved 681-step prefix plus unseen responses; excluded historical duplicates are not new updates. Oversized responses remain untrained.'}


def reconcile_metrics(path, step, order):
    """Discard only the metrics tail not incorporated in the restored checkpoint."""
    path = Path(path)
    lines = path.read_text().splitlines() if path.exists() else []
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A crash can interrupt the final append, after the last durable
            # checkpoint. Never accept a corrupt committed ledger record.
            if i != len(lines) - 1 or i < step:
                raise ValueError('Corrupt committed optimizer ledger')
    if len(rows) < step:
        raise ValueError('Checkpoint has no complete optimizer exposure ledger')
    for i, row in enumerate(rows[:step]):
        if row['step'] != i + 1 or row['example_id'] != order[i]['id']:
            raise ValueError('Optimizer ledger disagrees with checkpoint order')
    if len(lines) > step:
        archive = path.with_name('uncommitted_metrics_' + str(time.time_ns()) + '.jsonl')
        archive.write_text('\n'.join(lines[step:]) + '\n')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(row) + '\n' for row in rows[:step]))
        tmp.replace(path)
    return rows[:step]


def run(args):
    from training.fast_runtime import initialize, training_signature
    versions = initialize()
    import torch
    from training.curriculum import balanced_order
    from training.load_model import load
    from training.long_context import loss, SHORT_LIMIT
    from training.observation_consistency import validate

    data, out, cache_path = Path(args.data).resolve(), Path(args.out).resolve(), Path(args.cache).resolve()
    if (ROOT / 'out/PRIMITIVES_FIRST.json').exists():
        raise RuntimeError('Primitive implementation/validation hold is active')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    validate(data)
    cache_manifest = json.loads((cache_path / 'manifest.json').read_text())
    for path, expected in cache_manifest['bindings'].items():
        if sha(path) != expected:
            raise ValueError('Cache input or tokenizer code changed: ' + path)
    if cache_manifest['bindings'].get(str(data / 'manifest.json')) != sha(data / 'manifest.json'):
        raise ValueError('Cache was prepared from another dataset')
    probe = json.loads(Path(args.probe).read_text())
    initial = Path(args.init_adapter).resolve()
    initial_sha = sha(initial / 'adapter_model.safetensors')
    if not probe.get('passed') or probe['optimizer_updates'] != 0 or probe['versions'] != versions:
        raise ValueError('Current accelerated runtime has no passing real-model probe')
    if probe.get('training_code') != training_signature():
        raise ValueError('Training/loss/model implementation changed after the probe')
    if probe['adapter_sha256'] != initial_sha or probe['cache_manifest_sha256'] != sha(cache_path / 'manifest.json'):
        raise ValueError('Probe does not match the initialization weights and response cache')
    isolation = json.loads(Path(args.isolation).read_text())
    if not all(isolation['runs'].get(name, {}).get('ready') for name in ('bootstrap', 'main')):
        raise ValueError('Historical train/holdout isolation audit did not pass')
    from training.initialization_audit import audit as audit_initialization
    fresh = {}
    for name in ('bootstrap', 'main'):
        previous_data = isolation['runs'][name]['previous_data']
        fresh[name] = audit_initialization(previous_data, data, initial if name == 'main' else None)
    atomic(out / 'initialization_isolation.json', fresh)
    if not all(record['ready'] for record in fresh.values()):
        raise ValueError('Current initialization leaks into held-out data')
    train = ResponseCache(cache_path, 'train')
    order = balanced_order([dict(record, cache_index=i) for i, record in enumerate(train.records)])
    exposure(order, 0)
    target = len(order)
    if target != cache_manifest['splits']['train']['responses']:
        raise ValueError('Full-pass order does not cover all accepted responses')
    from training.response_exclusion import apply_policy
    order = apply_policy(order, args.exclude_policy, sha(cache_path / 'manifest.json'))
    target = len(order)
    identity = {'exclusion_policy_sha256': sha(args.exclude_policy), 'cache_manifest_sha256': sha(cache_path / 'manifest.json'),
                'data_sha256': sha(data / 'manifest.json'), 'code_sha256': implementation_digest(),
                'initial_adapter_sha256': initial_sha, 'versions': versions,
                'probe_sha256': sha(args.probe), 'learning_rate': args.learning_rate}
    checkpoint = out / 'checkpoint'
    if not checkpoint.exists() and (out / 'checkpoint.previous').exists():
        (out / 'checkpoint.previous').rename(checkpoint)
    resume = checkpoint.exists()
    if not resume:
        raise ValueError('Missing migrated checkpoint; refusing to replay historical prefix from fresh weights')
    step = 0
    if resume:
        previous = json.loads((checkpoint / 'state.json').read_text())
        if previous['identity'] != identity:
            raise ValueError('Resume identity changed; use a new run directory')
        step = previous['step']
        if step < json.loads(Path(args.exclude_policy).read_text())['checkpoint_step']:
            raise ValueError('Checkpoint predates exclusion migration')
        if previous['coverage'] != exposure(order, step):
            raise ValueError('Checkpoint response coverage is inconsistent')
    reconcile_metrics(out / 'metrics.jsonl', step, order)
    atomic(out / 'curriculum.json', {'policy': 'Preserve committed prefix; skip previously learned canonical responses and duplicates in remaining schedule',
           'target_responses': target, 'order': [{k: x[k] for k in ('id', 'tool', 'group', 'cache_index')} for x in order]})
    status = {'pid': os.getpid(), 'stage': 'loading_model', 'step': step,
              'target_responses': target, 'model_promoted': False, 'identity': identity}
    atomic(out / 'status.json', status)
    model, tokenizer = load(checkpoint / 'adapter' if resume else initial)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=.01)
    if resume:
        saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
        if saved['step'] != step:
            raise ValueError('Optimizer and exposure checkpoint steps disagree')
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        del saved
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save():
        pending = out / 'checkpoint.pending'
        if pending.exists():
            shutil.rmtree(pending)
        pending.mkdir()
        model.save_pretrained(pending / 'adapter')
        tokenizer.save_pretrained(pending / 'adapter')
        torch.save({'optimizer': optimizer.state_dict(), 'step': step,
                    'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, pending / 'optimizer.pt')
        atomic(pending / 'state.json', {'step': step, 'identity': identity,
               'coverage': exposure(order, step), 'quality_evaluated': False})
        for path in pending.rglob('*'):
            if path.is_file():
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
        previous = out / 'checkpoint.previous'
        if previous.exists():
            shutil.rmtree(previous)
        if checkpoint.exists():
            checkpoint.rename(previous)
        pending.rename(checkpoint)
        fd = os.open(out, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        atomic(out / 'optimizer_coverage.json', exposure(order, step))

    started = time.time()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    with (out / 'metrics.jsonl').open('a', buffering=1) as ledger:
        while step < target and not stop_requested:
            if shutil.disk_usage(out).free < 5 * 1024**3:
                status['stop_reason'] = 'disk_reserve'
                break
            example = train[order[step]['cache_index']]
            optimizer.zero_grad(set_to_none=True)
            t = time.perf_counter()
            value = loss(model, example)
            scalar = float(value.detach())
            if not math.isfinite(scalar):
                raise RuntimeError('Nonfinite loss')
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not bool(torch.isfinite(norm)) or float(norm) <= 0:
                raise RuntimeError('Invalid adapter gradient')
            optimizer.step()
            step += 1
            record = {'step': step, 'example_id': example['id'], 'tool': example['tool'],
                      'tokens_sha256': example['tokens_sha256'], 'tokens': len(example['ids']),
                      'response_tokens': len(example['ids']) - example['prefix'],
                      'activation_cpu_offload': len(example['ids']) > SHORT_LIMIT,
                      'loss': scalar, 'gradient_norm': float(norm),
                      'seconds': time.perf_counter() - t}
            ledger.write(json.dumps(record) + '\n')
            ledger.flush()
            os.fsync(ledger.fileno())
            status.update(stage='training', step=step, last=record, updated_at=time.time())
            atomic(out / 'status.json', status)
            print(json.dumps(record), flush=True)
            if step == 1 or step % args.save_every == 0:
                save()
        save()
    state = exposure(order, step)
    state.update(elapsed_seconds_this_session=time.time() - started,
                 oversized_responses_excluded=cache_manifest['splits']['train']['excluded_responses'],
                 adapter=str(checkpoint / 'adapter'), quality_evaluated=False, model_promoted=False)
    atomic(out / 'result.json', state)
    status.update(stage='awaiting_geometry_evaluation' if step == target else 'checkpointed', step=step)
    atomic(out / 'status.json', status)
    train.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('data', 'cache', 'out', 'probe', 'isolation', 'init-adapter'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--exclude-policy', required=True)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--learning-rate', type=float, default=5e-5)
    args = p.parse_args()
    try:
        if args.save_every < 1 or not 0 < args.learning_rate < 1:
            raise ValueError('Invalid checkpoint interval or learning rate')
        run(args)
    except BaseException as error:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        atomic(Path(args.out) / 'failure.json', {'error': repr(error), 'time': time.time(), 'pid': os.getpid()})
        raise
