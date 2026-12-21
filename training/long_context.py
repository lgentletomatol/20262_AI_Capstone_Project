"""Full-history supplemental loss with saved-tensor CPU offload for long inputs.

No messages, tool observations, response tokens or gradients are truncated.
Saved tensors preserve values, shape and strides through training.stride_offload.
The default pinned save_on_cpu allocation makes tensors contiguous, which can
change the numerical path of backward matrix products after restoration.

CPU tests establish gradient semantics only. A real-model CUDA probe is required
inside the future supplemental process before any optimizer update.
"""
from contextlib import nullcontext
import math,time

SHORT_LIMIT=12288
LONG_LIMIT=24576

def complete_history_coverage(examples,path):
    """No late operation/report may silently disappear from documented workflows."""
    import json
    from pathlib import Path
    available={x['id'] for x in examples};expected=set();families=set()
    for line in Path(path).read_text().splitlines():
        row=json.loads(line)
        if row.get('provenance')!='synthetic_documented_engineering':continue
        families.add(row['family'])
        for i,message in enumerate(row['messages']):
            if message.get('role')!='assistant':continue
            calls=message.get('tool_calls',[])
            name=calls[0]['function']['name'] if calls else ('final_report' if message.get('content') else None)
            if name and name not in {'get_model','export_step','render_views','inspect_body'}:expected.add(f"{row['id']}:{i}")
    missing=sorted(expected-available)
    return {'ready':not missing,'required_responses':len(expected),'covered_responses':len(expected&available),'missing':missing,'families':sorted(families),'scope':'Every supervised operation and final-report target from documented workflows, with untruncated prior history.'}

def loss(model,example,*,force_offload=False,pin_memory=True,loss_function=None):
    import torch
    if loss_function is None:
        from training.train import loss_for
        loss_function=loss_for
    offload=force_offload or len(example['ids'])>SHORT_LIMIT
    from training.stride_offload import saved_tensors_on_cpu
    context=saved_tensors_on_cpu(pin_memory=pin_memory) if offload else nullcontext()
    with context:return loss_function(model,example)

def gpu_probe(model,examples,destination):
    """Zero updates: compare short gradients, then probe input/response extremes."""
    import torch
    from training.batch import atomic
    from pathlib import Path
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA probe required')
    longest=max(examples,key=lambda x:len(x['ids']));shortest=min(examples,key=lambda x:len(x['ids']))
    largest_response=max(examples,key=lambda x:len(x['ids'])-x['prefix'])
    if len(shortest['ids'])>SHORT_LIMIT:raise ValueError('No ordinary-length baseline for gradient comparison')
    if len(longest['ids'])<=SHORT_LIMIT:raise ValueError('No long-context input to probe')
    if len(longest['ids'])>LONG_LIMIT:raise ValueError('Input exceeds full-context supplemental limit')
    parameters={name:p for name,p in model.named_parameters() if p.requires_grad}
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all();was_training=model.training
    model.train();started=time.monotonic();result={'passed':False,'optimizer_updates':0,'short_tokens':len(shortest['ids']),'long_tokens':len(longest['ids']),'long_example_id':longest['id'],'offload_threshold':SHORT_LIMIT,'maximum_context':LONG_LIMIT}
    def reset():
        model.zero_grad(set_to_none=True);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
    def backward(example,force):
        value=loss(model,example,force_offload=force)
        scalar=float(value.detach())
        if not math.isfinite(scalar):raise ValueError('Nonfinite probe loss')
        value.backward();torch.cuda.synchronize()
        if not any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in parameters.values()):raise ValueError('Probe has no nonzero adapter gradients')
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in parameters.values()):raise ValueError('Probe has nonfinite gradients')
        return scalar
    try:
        print('long_context_probe: ordinary-context baseline backward',flush=True)
        reset();baseline=backward(shortest,False)
        grads={name:p.grad.detach().cpu().clone() for name,p in parameters.items() if p.grad is not None}
        print('long_context_probe: same-input offloaded backward and gradient comparison',flush=True)
        reset();offloaded=backward(shortest,True)
        if abs(baseline-offloaded)>1e-6:raise ValueError('CPU offload changes the short-input loss')
        current={name for name,p in parameters.items() if p.grad is not None}
        if set(grads)!=current:raise ValueError('CPU offload changes gradient participation')
        comparisons=[]
        for name in sorted(current):
            a,b=parameters[name].grad.detach().cpu().float(),grads[name].float()
            comparisons.append({'name':name,'error_squared':float((a-b).square().sum()),'reference_norm_squared':float(b.square().sum()),'max_absolute':float((a-b).abs().max()),'passed':bool(torch.allclose(a,b,rtol=1e-4,atol=1e-6))})
        failed=[x for x in comparisons if not x['passed']]
        result['gradient_equivalence']={'passed':not failed,'parameter_tensors':len(current),'baseline_loss':baseline,'offloaded_loss':offloaded,'gradient_relative_l2':math.sqrt(sum(x['error_squared'] for x in comparisons)/max(sum(x['reference_norm_squared'] for x in comparisons),1e-30)),'failed_tensors':len(failed),'largest_errors':sorted(comparisons,key=lambda x:x['error_squared'],reverse=True)[:20],'tolerances':{'rtol':1e-4,'atol':1e-6}}
        if failed:raise ValueError('CPU offload changes gradients; see per-tensor comparison')
        del grads
        result['inputs']=[]
        for example in {x['id']:x for x in [longest,largest_response]}.values():
            print('long_context_probe:',example['id'],'tokens',len(example['ids']),'response_tokens',len(example['ids'])-example['prefix'],flush=True)
            reset();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            value=backward(example,True)
            result['inputs'].append({'id':example['id'],'tokens':len(example['ids']),'response_tokens':len(example['ids'])-example['prefix'],'loss':value,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
        result['peak_allocated_bytes']=max(x['peak_allocated_bytes'] for x in result['inputs'])
        result['peak_reserved_bytes']=max(x['peak_reserved_bytes'] for x in result['inputs'])
        result['device_total_bytes']=torch.cuda.get_device_properties(0).total_memory
        result['estimated_adam_state_bytes']=sum(2*p.numel()*max(4,p.element_size()) for p in parameters.values())
        result['required_free_margin_bytes']=1024**3
        if result['peak_reserved_bytes']+result['estimated_adam_state_bytes']+result['required_free_margin_bytes']>result['device_total_bytes']:
            raise RuntimeError('Insufficient estimated optimizer-state headroom after long-context backward')
        result['passed']=True
    except Exception as error:
        result['error']=repr(error)
        raise
    finally:
        result['elapsed_seconds']=time.monotonic()-started
        result['scope']='Actual current adapter, longest input and largest response; loss/gradient equivalence and CUDA feasibility for these examples, no optimizer update, all-input memory guarantee or CAD quality claim.'
        atomic(Path(destination),result)
        reset();torch.cuda.empty_cache();model.train(was_training)
    return result
