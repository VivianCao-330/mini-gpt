from pathlib import Path
import json,time,sys,hashlib,types,os
E=Path(__file__).resolve().parent;H=E.parent/'cuda_handoff_20261103/paired_runtime'
sys.path.insert(0,str(H))
import torch
from study_model import make_study_model,StudyRoPE
from corpus_sampler import PackedCorpus,digest
from train_cuda import evaluate
R=Path('/Users/caovivian/Documents/Codex/2026-10-26/referenced-chatgpt-conversation-this-is-an/outputs/mini-gpt/research/rope_study')
out=E/'frequency';out.mkdir(exist_ok=True)
selected=[r for r in json.loads((E/'pretest_selection_lock.json').read_text())['selected'] if r['choice']=='final']
def write(name,obj):
 p=out/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));q.replace(p)
def describe():
 rows=[]
 for run in selected:
  folder=Path(run['checkpoint']).parent
  initial=json.loads((folder/'initialization.json').read_text())['frequencies']
  trajectory=[json.loads(x) for x in (folder/'diagnostics.jsonl').read_text().splitlines()]
  series=[]
  for row in trajectory:
   values=row['effective_frequencies'];flat=torch.tensor([x for v in values.values() for x in v]);start=torch.tensor([x for k in values for x in initial[k]])
   series.append(dict(step=row['step'],min=float(flat.min()),max=float(flat.max()),negative=int((flat<0).sum()),zero=int((flat==0).sum()),finite=bool(flat.isfinite().all()),mean_absolute_change=float((flat-start).abs().mean()),max_absolute_change=float((flat-start).abs().max())))
  rows.append(dict(method=run['method'],seed=run['seed'],initial=initial,final=trajectory[-1]['effective_frequencies'],trajectory=series,source_diagnostics_sha256=digest(folder/'diagnostics.jsonl')))
 write('descriptive.json',dict(status='completed',runs=rows,note='Counts are per-layer effective frequency entries, including repeated shared values; not independent parameter counts.'))
 return rows
describe()
if '--stats-only' in sys.argv:sys.exit(0)
write('status.json',dict(status='waiting_for_existing_evaluations'))
while True:
 state=json.loads((E/'followup_state.json').read_text())
 if state['status']=='evaluations_completed_frequency_and_report_pending':break
 if state['status']=='failed':raise RuntimeError(state)
 os.kill(12392,0);time.sleep(60)
assert not (out/'interventions.json').exists(),'Never overwrite existing interventions'
torch.set_num_threads(4);records=[];started=time.perf_counter()
for run in selected:
 path=Path(run['checkpoint']);folder=path.parent
 assert digest(path)==run['checkpoint_sha256']
 ck=torch.load(path,map_location='cpu',weights_only=True);p=ck['protocol']
 for name,expected in p['sources'].items():assert digest(H/name)==expected
 assert ck['step']==36000
 corpus=R/'corpus_v1/expanded';assert digest(corpus/'manifest.json')==p['corpus_manifest_sha256']
 model=make_study_model(p['model'],p['seed'],**p['factors']);model.load_state_dict(ck['model'],strict=True);model.eval()
 modules=[(n,m) for n,m in model.named_modules() if isinstance(m,StudyRoPE)]
 initial=json.loads((folder/'initialization.json').read_text())['frequencies'];saved={n:m.frequency().detach().clone() for n,m in modules}
 dev=PackedCorpus(corpus,'dev',p['context'])
 for intervention in ['trained','initialization_reset','standard_reset','within_layer_permutation','slowest_half_zero','fastest_half_zero']:
  g=torch.Generator().manual_seed(123456);shared={}
  for name,m in modules:
   v=saved[name].clone()
   if intervention=='initialization_reset':v=torch.tensor(initial[name])
   elif intervention=='standard_reset':v=m.base_frequency.detach().clone()
   elif intervention=='within_layer_permutation':
    key=id(m.frequency_parameter)
    if key not in shared:shared[key]=torch.randperm(len(v),generator=g)
    v=v[shared[key]]
   elif intervention in ('slowest_half_zero','fastest_half_zero'):
    order=v.abs().argsort();indices=order[:len(v)//2] if intervention=='slowest_half_zero' else order[len(v)//2:];v[indices]=0
   assert v.isfinite().all()
   m.frequency=types.MethodType(lambda self,value=v:value,m)
  value,count=evaluate(model,dev,p['development_sampling_seed'],20,p['batch_size'],torch.device('cpu'))
  if intervention=='trained':
   baseline=value;last=json.loads((folder/'loss.jsonl').read_text().splitlines()[-1]);assert abs(baseline-last['dev_main_loss'])<1e-4
  if run['method']=='fixed' and intervention in ('initialization_reset','standard_reset'):assert abs(value-baseline)<1e-7
  records.append(dict(method=run['method'],seed=run['seed'],intervention=intervention,dev_nll=value,delta_vs_trained=value-baseline,scored_tokens=count,checkpoint_sha256=run['checkpoint_sha256']))
  write('interventions.json',dict(status='evaluating',runs=records));print(run['method'],run['seed'],intervention,value,flush=True)
 assert digest(path)==run['checkpoint_sha256'];del model,ck
write('interventions.json',dict(status='completed',runs=records,wall_seconds=time.perf_counter()-started,limitations=['Exploratory development-set diagnostic, not independent generalization evidence','Acute perturbation measures dependence and coadaptation, not benefit of retraining with another frequency','Zeroing frequencies leaves dimensions present with zero rotation','Shared parameters use one common permutation; no retraining or checkpoint mutation']))
write('status.json',dict(status='completed'))
