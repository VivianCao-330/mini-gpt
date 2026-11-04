"""Resource smoke only: synthetic inputs, never test-set data or model selection."""
import json,time,gc
from pathlib import Path
import torch
from study_model import make_study_model,StudyRoPE
from train_study import token_loss

torch.set_num_threads(4);torch.use_deterministic_algorithms(True,warn_only=True);device=torch.device('mps');records=[]
cfg=dict(vocab_size=513,d_model=384,n_heads=6,d_ff=1536,n_layers=8,qk_norm=True,ffn_bias=False)
conditions=[('fixed',dict(initialization='standard',sharing='global',parameterization='direct',train_frequency=False)),('lerope_style',dict(initialization='standard',sharing='global',parameterization='log')),('original_random_layer_direct',dict(initialization='random',sharing='layer',parameterization='direct',independent_layer_initialization=True))]
for name,options in conditions:
 model=make_study_model(cfg,42,**options).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95));g=torch.Generator().manual_seed(31415);x=torch.randint(0,513,(8,512),generator=g).to(device);y=torch.randint(0,513,(8,512),generator=g).to(device);docs=(torch.arange(512)//128)[None,:].expand(8,-1).to(device)
 ordinary=[p for n,p in model.named_parameters() if 'frequency_parameter' not in n];freq=[p for n,p in model.named_parameters() if 'frequency_parameter' in n and p.requires_grad];times=[]
 for step in range(6):
  torch.mps.synchronize();begin=time.perf_counter();optimizer.zero_grad(set_to_none=True);v,_=token_loss(model,x,y,docs);v.backward();torch.nn.utils.clip_grad_norm_(ordinary,1.,error_if_nonfinite=True);torch.nn.utils.clip_grad_norm_(freq,1.,error_if_nonfinite=True);optimizer.step();torch.mps.synchronize();wall=time.perf_counter()-begin
  if step>=3:times.append(wall)
 records.append(dict(condition=name,total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),steady_step_seconds=times,mean_step_seconds=sum(times)/len(times),mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),caution='3 measured synthetic steps after3warmup steps; no validation/checkpoint; preliminary resource smoke, not rigorous wall-clock comparison'))
 print(name,records[-1]['mean_step_seconds'],flush=True);del optimizer,model,x,y,docs;gc.collect();torch.mps.empty_cache()
out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research/resource_smoke.json');out.write_text(json.dumps(records,indent=2))
