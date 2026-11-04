"""Full-size initialization audit without training or sealed data access."""
import hashlib,json,time,gc
from pathlib import Path
import torch
from study_model import make_study_model,StudyRoPE
out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');plan=json.loads((out/'prospective_training_protocol.json').read_text());torch.set_num_threads(4);rows=[];common=None;initial_by_kind={};start=time.perf_counter()
for condition in plan['exploratory_factorial']:
 factors=dict(initialization=condition['initialization'],sharing=condition['sharing'],parameterization=condition['parameterization'],train_frequency=not condition.get('frozen',False),independent_layer_initialization=condition.get('independent_layer_initialization',False))
 model=make_study_model(plan['model'],42,**factors);h=hashlib.sha256()
 for name,value in model.state_dict().items():
  if 'rope.' not in name:h.update(name.encode());h.update(value.detach().numpy().tobytes())
 current=h.hexdigest()
 if common is None:common=current
 assert current==common,'Common initialization differs: '+condition['id']
 frequencies=[m.frequency().detach().clone() for m in model.modules() if isinstance(m,StudyRoPE)];frequency_params={id(m.frequency_parameter):m.frequency_parameter for m in model.modules() if isinstance(m,StudyRoPE)};count=sum(p.numel() for p in frequency_params.values() if p.requires_grad)
 expected=0 if condition.get('frozen') else 32*(1 if factors['sharing']=='global' else plan['model']['n_layers']);assert count==expected
 if not factors['independent_layer_initialization']:
  for f in frequencies:torch.testing.assert_close(f,frequencies[0],atol=0,rtol=0)
  if factors['initialization'] in initial_by_kind:torch.testing.assert_close(frequencies[0],initial_by_kind[factors['initialization']],atol=1e-7,rtol=1e-6)
  else:initial_by_kind[factors['initialization']]=frequencies[0]
 rows.append(dict(condition=condition['id'],common_parameter_sha256=current,total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),trainable_frequency_parameters=count,initial_frequencies_finite=all(torch.isfinite(f).all().item() for f in frequencies),initial_frequencies_positive=all((f>0).all().item() for f in frequencies)))
 del model;gc.collect()
(out/'full_size_initialization_audit.json').write_text(json.dumps(dict(status='passed',seed=42,runs=rows,wall_seconds=time.perf_counter()-start,definition='Full384width8layer model, no training or test scoring; same non-RoPE initial parameter tensors in all11conditions',count_note='Frozen frequencies are nontrainable Parameters for a common checkpoint interface, so total includes32 constant parameters; do not treat them as extra trainable capacity'),indent=2));print('All11 full-sized conditions share initial main weights; frequency parameter counts verified',flush=True)
