"""Grounded encoder input and optional cavity measurement; never proposes edits."""
import json,tempfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import cad
from .encoder_bridge import analyze, attach, attach_analysis

def grounded_context(session,prompt):
    with tempfile.TemporaryDirectory(prefix='agent-context-') as tmp:
        path=Path(tmp)/'current.step';cad.save_step(session.model.shape,path)
        _,ctx=attach(session,path,observation_only=True)
    return summarize_context(ctx)


def encode_step_input(session, prompt, *, cache=None, source_sha=None, timings=None):
    """Return planner observations and labeled PNG for the current EditSession.

    An optional caller-owned OrderedDict can cache freshly imported inputs.
    Supply source_sha only for the unedited snapshot whose bytes it identifies.
    """
    from .render import render
    timings = {} if timings is None else timings
    key = source_sha
    cached = cache.get(key) if cache is not None and key is not None else None
    if cached is None:
        with tempfile.TemporaryDirectory(prefix='agent-context-') as tmp:
            snapshot = Path(tmp)/'current.step'
            cad.save_step(session.model.shape, snapshot)
            # The encoder subprocess reads the snapshot while the renderer meshes the live shape.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(analyze, snapshot, observation_only=True)
                started = time.monotonic()
                png = render(session.model, labels=True)
                rendered = time.monotonic()
                data = future.result()
                timings['input_render_seconds'] = rendered - started
                timings['encoder_wait_after_render_seconds'] = time.monotonic() - rendered
        ctx = attach_analysis(session, data)
        if cache is not None and key is not None:
            packed = json.dumps(ctx, ensure_ascii=False, separators=(',', ':')).encode()
            if len(packed) + len(png) <= 4 * 1024**2:
                cache[key] = packed, png
                if len(cache) > 8:
                    cache.popitem(last=False)
    else:
        timings['input_render_seconds'] = 0.
        timings['encoder_wait_after_render_seconds'] = 0.
        cache.move_to_end(key)
        packed, png = cached
        ctx = json.loads(packed)
        session.encoder_context = ctx
    timings['input_cache_hit'] = int(cached is not None)
    return summarize_context(ctx), png


def summarize_context(ctx):
    mapping=ctx['face_mapping']['mapping']
    groups=[]
    for group in ctx['groups']:
        ids=sorted({fid for face in group['face_ids'] for fid in mapping.get(face,{}).get('agent_ids',[])})
        groups.append({'encoder_group':group['id'],'label_candidate':group['label'],'agent_ids':ids})
    result={'encoder_measurements':ctx['measurements'],'groups':groups[:32],
            'mapping_coverage':{'matched':len(mapping),'ambiguous':len(ctx['face_mapping']['ambiguous']),'unmatched':len(ctx['face_mapping']['unmatched'])},
            'notice':'Encoder groups are candidates. Listed agent_ids are geometry-matched. Use get_model for current exact IDs/dimensions; analyze_encoder for full details.'}
    return result
