"""Evaluation-only interventions. No training or source checkpoint writes."""
import csv,hashlib,inspect,json,time
from pathlib import Path
import torch
from model import GPT,RoPE
from experiments import batch,loss,digest
root=Path(__file__).resolve().parents[2]
out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research')
protected=root/'model.py';before=digest(protected);torch.set_num_threads(4)
ids=torch.load(root/'data/validation_tokens.pt',weights_only=True)
records=[];started=time.perf_counter()
for seed in (42,43,44):
 for kind,tree in [('rope_fixed','rope_long_mps_20261102'),('rope_learnable','rope_long_mps_20261102'),('rope_random_learnable','rope_random_mps_20261102')]:
  folder=root/'results'/tree/f'seed{seed}'/f'{kind}_seed{seed}'
  manifest=json.loads((folder/'manifest.json').read_text());assert digest(folder/'checkpoint.pt')==manifest['checkpoint_sha256']
  ck=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu');c=ck['config'];model=GPT(**{k:v for k,v in c.items() if k in inspect.signature(GPT).parameters});model.load_state_dict(ck['model'],strict=True);model.eval()
  modules=[(name,m) for name,m in model.named_modules() if isinstance(m,RoPE)];saved={name:m.inv_freq.detach().clone() for name,m in modules}
  for intervention in ('trained','initialization_reset','standard_reset','within_layer_permutation','slowest_half_zero','fastest_half_zero'):
   g=torch.Generator().manual_seed(123456)
   with torch.no_grad():
    for name,m in modules:
     v=saved[name].clone()
     if intervention=='initialization_reset' and kind=='rope_random_learnable':
      initial_file=folder.parent/'random_initial_frequencies.json'
      v=torch.tensor(json.loads(initial_file.read_text())['frequencies'][name])
     elif intervention in ('initialization_reset','standard_reset'):v=10000**(-torch.arange(0,m.head_dim,2).float()/m.head_dim)
     elif intervention=='within_layer_permutation':v=v[torch.randperm(len(v),generator=g)]
     elif intervention in ('slowest_half_zero','fastest_half_zero'):
      ranked=v.abs().argsort();selected=ranked[:len(v)//2] if intervention=='slowest_half_zero' else ranked[len(v)//2:];v[selected]=0
     m.inv_freq.copy_(v)
    rng=torch.Generator().manual_seed(seed+2)
    values=[loss(model,*batch(ids,c,rng,'cpu')).item() for _ in range(20)]
   value=sum(values)/len(values)
   if intervention=='trained':
    baseline=value;assert abs(value-manifest.get('final_val_main_loss',value))<1e-4
    logged=list(csv.DictReader((folder/'loss.csv').open()))[-1];assert abs(value-float(logged['val_main_loss']))<1e-4
   records.append(dict(seed=seed,condition=kind,intervention=intervention,validation_main_loss=value,delta_vs_trained=value-baseline,batch_losses=values))
   (out/'frequency_interventions.json').write_text(json.dumps(dict(status='running',runs=records,definition='Same 20 fixed validation batches per seed; no retraining. Halves ranked by absolute trained frequency independently per layer.'),indent=2))
  print(seed,kind,'done',flush=True)
  del model,ck
assert digest(protected)==before,'User model changed during this read-only run; examine user edits, do not restore automatically.'
(out/'frequency_interventions.json').write_text(json.dumps(dict(status='completed',runs=records,wall_seconds=time.perf_counter()-started,protected_model_unchanged=True,definition='Same 20 fixed validation batches per seed; no retraining. Halves ranked by absolute trained frequency independently per layer.',limitations=['Validation set reused from model selection; exploratory mechanism diagnostic, not independent generalization evidence.','Reset/permutation changes trained parameter alignment; degradation demonstrates dependence/co-adaptation, not superiority of learned initializations.','Zeroing slow frequencies is not removing dimensions; vectors remain and rotate by zero.']),indent=2))
