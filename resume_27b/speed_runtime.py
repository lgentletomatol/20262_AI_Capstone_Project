"""Use one recurrence cache per checkpoint frame. Keep reference arithmetic."""
from contextvars import ContextVar
from contextlib import contextmanager, nullcontext
from functools import partial
import inspect, time, math, json
import torch
from training.stride_offload import saved_tensors_on_cpu

frame = ContextVar('delta_frame',default=None)
@contextmanager
def scope(box,replay):
    token=frame.set((box,replay))
    try: yield
    finally: frame.reset(token)

def contexts():
    box=[]
    return scope(box,False),scope(box,True)

class Speed:
    def __init__(self,net):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q
        self.module=q
        self.base=q.torch_chunk_gated_delta_rule
        self.layers=[(m,m._gradient_checkpointing_func) for m in net.modules()
                     if getattr(m,'gradient_checkpointing',False) and hasattr(m,'_gradient_checkpointing_func')]
        assert len(self.layers)>=64
        fn=inspect.getclosurevars(self.base).nonlocals['ReferenceForward']
        self.fast=inspect.getclosurevars(fn.backward).nonlocals['accelerated']
        reference=inspect.unwrap(self.base)
        self.hits=0
        class Cached(torch.autograd.Function):
            @staticmethod
            def forward(ctx,query,key,value,g,beta,normalize,chunk_size):
                ctx.save_for_backward(query,key,value,g,beta)
                ctx.normalize=normalize
                ctx.chunk_size=chunk_size
                entry=frame.get()
                if entry and entry[1]:
                    self.hits+=1
                    return entry[0].pop(0)
                y=reference(query,key,value,g,beta,use_qk_l2norm_in_kernel=normalize,chunk_size=chunk_size)[0]
                if entry: entry[0].append(y.detach())
                return y
            backward=staticmethod(fn.backward)
        def memo(query,key,value,g,beta,chunk_size=64,initial_state=None,output_final_state=False,
                 use_qk_l2norm_in_kernel=False,**kwargs):
            assert initial_state is None and not output_final_state and kwargs.get('cu_seqlens') is None
            return Cached.apply(query,key,value,g,beta,use_qk_l2norm_in_kernel,chunk_size),None
        self.memo=memo
        self.mode=None
    def configure(self,mode,n):
        # Long examples keep the original bounded-memory path.
        if n>13500: mode='original'
        self.hits=0
        if self.mode!=mode:
            self.module.torch_chunk_gated_delta_rule={'original':self.base,'gpu':self.base,
                'memo':self.memo,'memo_cpu':self.memo,'fla':self.fast}[mode]
            for m,func in self.layers:
                m._gradient_checkpointing_func=partial(func,context_fn=contexts) if mode.startswith('memo') else func
            self.mode=mode
        return saved_tensors_on_cpu(pin_memory=False) if mode in ('original','memo_cpu') else nullcontext()

def qualify(engine,example,params,optim,cases,report):
    results=[]
    active=['original','gpu','memo','fla']
    cpu,gpu=torch.get_rng_state(),torch.cuda.get_rng_state()
    def probe(path,mode):
        optim.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        start=time.perf_counter()
        stats=example(path,mode)
        torch.cuda.synchronize()
        stats.update(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                     mode=mode,hits=engine.hits)
        assert mode==engine.mode and (mode!='memo' or engine.hits==48)
        grads=torch.cat([p.grad.detach().float().flatten().cpu() for p in params if p.grad is not None])
        return stats,grads
    for stage,path in cases:
        print('qualification',stage,path,flush=True)
        for mode in active.copy():
            try:
                stats,g=probe(path,mode)
                if mode=='original':
                    baseline=stats;ref=g
                err=float((ref-g).norm()/ref.norm())
                dl=abs(stats['loss']-baseline['loss'])
                assert math.isfinite(err+dl) and ref.norm()>0
                ok=dl<=.03 and err<=.08 and stats['peak_gib']<45.0
                if mode!='fla':ok=ok and err==0 and dl==0
                stats.update(stage=stage,relative_l2=err,loss_diff=dl,passed=ok)
                if not ok:
                    if mode=='original':raise RuntimeError('baseline invalid')
                    active.remove(mode)
            except Exception as exc:
                if mode=='original':raise
                stats=dict(mode=mode,stage=stage,error=repr(exc)[:500],passed=False)
                active.remove(mode)
            results.append(stats)
            print('comparison',stats,flush=True)
            report(results)
    optim.zero_grad(set_to_none=True)
    torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu)
    torch.cuda.empty_cache()
    times={m:sum(r['seconds'] for r in results if r['mode']==m) for m in active}
    best=min(times,key=times.get)
    if times[best]>.97*times['original']:best='original'
    return best
