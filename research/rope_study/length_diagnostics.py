"""Document-contained matched suffix diagnostics; existing validation only."""
import csv,hashlib,inspect,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GPT,RoPE
from experiments import digest
root=Path(__file__).resolve().parents[2];out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');protected=digest(root/'model.py');torch.set_num_threads(4);torch.manual_seed(88217)
tokens=torch.load(root/'data/validation_tokens.pt',weights_only=True);ends=(tokens==512).nonzero().flatten().tolist();starts=[0]+[x+1 for x in ends];docs=[(a,b) for a,b in zip(starts,ends+[len(tokens)]) if b-a>=1025];assert len(docs)>0
records=[];offsets=[];begin=time.perf_counter()
for seed in (42,43,44):
 for kind,tree in [('rope_fixed','rope_long_mps_20261102'),('rope_learnable','rope_long_mps_20261102'),('rope_random_learnable','rope_random_mps_20261102')]:
  folder=root/'results'/tree/f'seed{seed}'/f'{kind}_seed{seed}';m=json.loads((folder/'manifest.json').read_text());assert digest(folder/'checkpoint.pt')==m['checkpoint_sha256'];ck=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True);c=ck['config'];model=GPT(**{k:v for k,v in c.items() if k in inspect.signature(GPT).parameters});model.load_state_dict(ck['model'],strict=True);model.eval()
  with torch.no_grad():
   for T in (128,256,512,1024):
    vals=[]
    for a,b in docs:
     x=tokens[b-T-1:b-1].unsqueeze(0);target=tokens[b-64:b].unsqueeze(0);logits=model(x);vals.append(F.cross_entropy(logits[:,-64:].flatten(0,1),target.flatten()).item())
    records.append(dict(seed=seed,condition=kind,context=T,scored_suffix_tokens=64,documents=len(docs),mean_nll=sum(vals)/len(vals),document_nll=vals))
   a,b=docs[0];x=tokens[b-129:b-1].unsqueeze(0);base=model(x)
   for delta in (512,10000):
    def shift(module,args,kwargs):return args,dict(kwargs,position_offset=kwargs.get('position_offset',0)+delta)
    hooks=[mod.register_forward_pre_hook(shift,with_kwargs=True) for mod in model.modules() if isinstance(mod,RoPE)]
    try:changed=model(x)
    finally:
     for hook in hooks:hook.remove()
    offsets.append(dict(seed=seed,condition=kind,position_shift=delta,max_logit_abs_difference=(base-changed).abs().max().item(),mean_logit_abs_difference=(base-changed).abs().mean().item()))
  print(seed,kind,'done',flush=True);del model,ck
assert digest(root/'model.py')==protected
(out/'length_diagnostics.json').write_text(json.dumps(dict(status='completed',matched_document_spans=docs,runs=records,position_shift_checks=offsets,wall_seconds=time.perf_counter()-begin,limitations=['Only six long validation documents; selected on length, not model outcome.','Same final 64 target tokens per document at every context size; no EOS crossing.','Models trained at context128; longer contexts are out of distribution.','Reused validation set, exploratory evidence not untouched test.','Position translation invariance is a numerical implementation check, not length generalization.']),indent=2))
