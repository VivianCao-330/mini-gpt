"""CPU development-loss recomputation and artifact audit for one completed run."""
import argparse,json,math,time
from datetime import datetime,timezone
from pathlib import Path
import torch
from corpus_sampler import PackedCorpus,digest
from study_model import make_study_model
from train_study import evaluate
ROOT=Path(__file__).resolve().parent

def verify(folder,corpus):
 folder=Path(folder);corpus=Path(corpus);status=json.loads((folder/'status.json').read_text());protocol=json.loads((folder/'protocol.json').read_text())
 if status['status']!='completed' or status['step']!=protocol['total_steps']:
  raise RuntimeError('Only completed runs can receive final verification')
 start=time.perf_counter();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 for name,expected in protocol['sources'].items():
  if digest(ROOT/name)!=expected or digest(folder/'source'/name)!=expected:raise RuntimeError('Training source identity mismatch')
 if digest(corpus/'manifest.json')!=protocol['corpus_manifest_sha256']:raise RuntimeError('Corpus manifest mismatch')
 rows=[json.loads(line) for line in (folder/'loss.jsonl').read_text().splitlines()]
 if len({r['step'] for r in rows})!=len(rows) or rows[-1]['step']!=protocol['total_steps']:raise RuntimeError('Incomplete or duplicate validation log')
 if any(not math.isfinite(r['dev_main_loss']) for r in rows):raise RuntimeError('Nonfinite development log')
 best=min(rows,key=lambda r:r['dev_main_loss']);dev=PackedCorpus(corpus,'dev',protocol['context']);checks=[]
 artifacts={p.name:digest(p) for p in sorted(folder.glob('checkpoint_*.pt'))}
 for choice,name,step in [('final','checkpoint_latest.pt',protocol['total_steps']),('dev_best','checkpoint_best.pt',best['step'])]:
  path=folder/name;ck=torch.load(path,map_location='cpu',weights_only=True)
  if ck['step']!=step or ck['protocol']!=protocol:raise RuntimeError('Checkpoint choice or protocol mismatch')
  if ck['processed']!=step*protocol['batch_size']*protocol['context']:raise RuntimeError('Processed token budget mismatch')
  if not all(torch.isfinite(v).all() for v in ck['model'].values() if v.is_floating_point()):raise RuntimeError('Nonfinite checkpoint weights')
  model=make_study_model(protocol['model'],protocol['seed'],**protocol['factors']);model.load_state_dict(ck['model'],strict=True)
  if sum(p.numel() for p in model.parameters())!=protocol['total_parameters']:raise RuntimeError('Parameter count mismatch')
  if sum(p.numel() for p in model.parameters() if p.requires_grad)!=protocol['trainable_parameters']:raise RuntimeError('Trainable parameter count mismatch')
  value,count=evaluate(model,dev,protocol['development_sampling_seed'],20,protocol['batch_size'],torch.device('cpu'))
  row=next(r for r in rows if r['step']==step);difference=value-row['dev_main_loss']
  if count!=row['dev_scored_tokens'] or abs(difference)>1e-4:raise RuntimeError('CPU development recomputation differs from log')
  if digest(path)!=artifacts[name]:raise RuntimeError('Completed checkpoint changed during verification')
  checks.append(dict(choice=choice,step=step,checkpoint_sha256=artifacts[name],logged_mps_nll=row['dev_main_loss'],cpu_nll=value,cpu_minus_mps=difference,scored_tokens=count));del model,ck
 tail=[r['dev_main_loss'] for r in rows if r['step'] in (4000,4250,4500,4750,5000)]
 return dict(status='verified',verified_utc=datetime.now(timezone.utc).isoformat(),source_run=str(folder.resolve()),verifier_sha256=digest(Path(__file__)),protocol_sha256=digest(folder/'protocol.json'),artifact_sha256=artifacts,checkpoints=checks,absolute_nll_tolerance=1e-4,initial_common_parameter_sha256=json.loads((folder/'initialization.json').read_text())['common_parameter_sha256'],pilot_selection_mean=sum(tail)/5 if protocol['total_steps']==5000 and len(tail)==5 else None,recorded_wall_seconds=rows[-1]['recorded_elapsed_seconds'],invocation_timing=json.loads((folder/'invocation_timing.json').read_text()),verification_wall_seconds=time.perf_counter()-start,sealed_test_accessed=False,scope='Final and dev-best strict CPU reconstruction and fixed20batch development recomputation; SHA256 of all saved checkpoints. Stage checkpoints hashed, not independently scored.')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--corpus',type=Path,default=ROOT/'corpus_v1/expanded');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError('Preserve previous verification')
 result=verify(a.run,a.corpus);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
