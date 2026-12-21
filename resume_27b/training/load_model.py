"""Load local FP8 base via CPU dequantization, then NF4 for adapter training on A6000.
Original FP8 checkpoint is read-only; no second full checkpoint is written.
"""
import os,gc,json,time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from inputs import model as BASE

def load(adapter=None):
    import torch,bitsandbytes as bnb
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,FineGrainedFP8Config
    from peft import LoraConfig,get_peft_model,PeftModel
    torch.set_num_threads(8);torch.manual_seed(71)
    print('loading FP8 and dequantizing on CPU',flush=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE),local_files_only=True,
        quantization_config=FineGrainedFP8Config(dequantize=True),dtype=torch.bfloat16,
        device_map={'':'cpu'},attn_implementation='sdpa')
    model.requires_grad_(False)
    print('CPU loaded; quantizing language linears to NF4',flush=True)
    names=[]
    for name,mod in list(model.named_modules()):
        if isinstance(mod,torch.nn.Linear) and 'visual' not in name and name!='lm_head':
            parent,_,child=name.rpartition('.');owner=model.get_submodule(parent) if parent else model
            new=bnb.nn.Linear4bit(mod.in_features,mod.out_features,bias=mod.bias is not None,
                    compute_dtype=torch.bfloat16,compress_statistics=True,quant_type='nf4')
            new.weight=bnb.nn.Params4bit(mod.weight.detach(),requires_grad=False,compress_statistics=True,quant_type='nf4')
            if mod.bias is not None:new.bias=torch.nn.Parameter(mod.bias.detach(),requires_grad=False)
            setattr(owner,child,new.to('cuda:0'));names.append(name)
    gc.collect();model.to('cuda:0')
    model.is_loaded_in_4bit=True
    # Training operates on the NF4 dequantization of the original FP8 base.
    # Inference validation must use the original FP8 base + this adapter too.
    if hasattr(model,'hf_quantizer'): del model.hf_quantizer
    if adapter:model=PeftModel.from_pretrained(model,str(adapter),is_trainable=True)
    else:model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=names,bias='none',task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads();model.config.use_cache=False
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    print('ready',len(names),torch.cuda.memory_allocated(),flush=True)
    return model,tok
