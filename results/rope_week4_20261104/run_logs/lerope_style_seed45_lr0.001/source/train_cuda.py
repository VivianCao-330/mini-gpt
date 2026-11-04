"""Independent, resumable factorial training; requires a frozen completed corpus."""
import argparse,csv,hashlib,json,math,os,random,time,platform
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F
from corpus_sampler import PackedCorpus,EpochSampler,digest
from study_model import make_study_model,StudyRoPE
ROOT=Path(__file__).resolve().parent

def lr_multiplier(step,total,warmup):
 if step<=warmup:return step/warmup
 return .5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))

def sync(device):
 if device.type=='mps':torch.mps.synchronize()
 elif device.type=='cuda':torch.cuda.synchronize(device)

def atomic_save(value,path):
 temporary=path.with_suffix('.partial');torch.save(value,temporary);temporary.replace(path)

def token_loss(model,x,y,docs):
 logits=model(x,document_ids=docs);valid=int((y!=-100).sum())
 if valid==0:raise ValueError('Batch has no supervised tokens')
 return F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100),valid

@torch.no_grad()
def evaluate(model,corpus,seed,batches,batch_size,device):
 model.eval();rng=torch.Generator().manual_seed(seed);indices=torch.randperm(corpus.block_count,generator=rng)[:min(corpus.block_count,batches*batch_size)];total=0.;tokens=0
 for part in indices.split(batch_size):
  x,y,docs=corpus.tensors(part.tolist(),device);value,n=token_loss(model,x,y,docs);total+=value.item()*n;tokens+=n
 return total/tokens,tokens

def main():
 p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--initialization',choices=['standard','random'],default='standard');p.add_argument('--sharing',choices=['global','layer'],default='global');p.add_argument('--parameterization',choices=['direct','log'],default='log');p.add_argument('--frozen',action='store_true');p.add_argument('--independent-layer-initialization',action='store_true');p.add_argument('--steps',type=int,default=36000);p.add_argument('--warmup',type=int,default=1000);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--device',choices=['cpu','mps','cuda'],default='cuda');p.add_argument('--tiny',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--stop-after',type=int);p.add_argument('--eval-interval',type=int,default=250);a=p.parse_args()
 if not 0<a.warmup<a.steps:raise ValueError('Require 0 < warmup < total steps')
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True,warn_only=a.device=='mps');torch.manual_seed(a.seed);device=torch.device(a.device)
 if device.type=='cuda':
  if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; run preflight.py first')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 cfg=dict(vocab_size=513,d_model=32 if a.tiny else 384,n_heads=4 if a.tiny else 6,d_ff=64 if a.tiny else 1536,n_layers=2 if a.tiny else 8,qk_norm=True,ffn_bias=False,mtp_block_num=0)
 T=8 if a.tiny else 512;B=2 if a.tiny else 8;train=PackedCorpus(a.corpus,'train',T);dev=PackedCorpus(a.corpus,'dev',T);sampler=EpochSampler(train,a.seed+1)
 factors=dict(initialization=a.initialization,sharing=a.sharing,parameterization=a.parameterization,train_frequency=not a.frozen,independent_layer_initialization=a.independent_layer_initialization);model=make_study_model(cfg,a.seed,**factors).to(device)
 initial_snapshot=None
 if not a.tiny:
  catalog=json.loads((ROOT/'paired_initial/manifest.json').read_text());matches=[z for z in catalog if z['seed']==a.seed and z['factors']==factors and z['model']==cfg]
  if len(matches)!=1:raise RuntimeError('Require exactly one audited Mac initialization')
  initial_snapshot=matches[0];base=ROOT/'paired_initial'
  for key in ('common','frequency'):
   if digest(base/initial_snapshot[key+'_file'])!=initial_snapshot[key+'_file_sha256']:raise RuntimeError('Initial snapshot hash mismatch')
  initial=torch.load(base/initial_snapshot['common_file'],map_location='cpu',weights_only=True);initial.update(torch.load(base/initial_snapshot['frequency_file'],map_location='cpu',weights_only=True));model.load_state_dict(initial,strict=True);del initial
 freq_ids={id(m.frequency_parameter) for m in model.modules() if isinstance(m,StudyRoPE)};freq=[p for p in model.parameters() if id(p) in freq_ids and p.requires_grad];ordinary=[p for p in model.parameters() if id(p) not in freq_ids and p.requires_grad]
 decay=[p for n,p in model.named_parameters() if id(p) not in freq_ids and p.requires_grad and p.ndim>=2 and n!='embedding.weight'];nodecay=[p for n,p in model.named_parameters() if id(p) not in freq_ids and p.requires_grad and (p.ndim<2 or n=='embedding.weight')]
 optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':.01},{'params':nodecay,'weight_decay':0.},{'params':freq,'weight_decay':0.}],lr=a.lr,betas=(.9,.95))
 source_names=('train_cuda.py','study_model.py','document_model.py','corpus_sampler.py');source_sha={n:digest(ROOT/n) for n in source_names};protocol=dict(environment=dict(python=platform.python_version(),pytorch=str(torch.__version__),platform=platform.platform(),device=a.device,dtype='float32',determinism='strict CPU/CUDA; warn-only MPS',cuda_runtime=torch.version.cuda,gpu=(torch.cuda.get_device_name(device) if device.type=='cuda' else None),tf32=False,amp=False),model=cfg,factors=factors,seed=a.seed,total_steps=a.steps,warmup=a.warmup,peak_lr=a.lr,context=T,batch_size=B,eval_interval=a.eval_interval,development_sampling_seed=20261102,corpus_manifest_sha256=digest(a.corpus/'manifest.json'),sources=source_sha,optimizer='AdamW beta=(0.9,0.95); decay .01 matrices except embeddings; norm/bias/embeddings/frequency no decay; separate ordinary/frequency clip1',sampler='shuffled nonoverlapping blocks per epoch; shard tails dropped; document boundaries masked and crossing targets ignored',train_blocks=train.block_count,dropped_training_tokens=train.dropped_tokens,total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frequency_trainable_parameters=sum(p.numel() for p in freq))
 protocol['initial_snapshot']=initial_snapshot
 start_step=0;elapsed=0.;best=float('inf');processed=0;supervised=0
 if a.resume:
  existing=json.loads((a.output/'protocol.json').read_text());assert existing==protocol,'Resume protocol/source mismatch'
  state=torch.load(a.output/'checkpoint_latest.pt',weights_only=True,map_location='cpu');model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);sampler.load_state_dict({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in state['sampler'].items()});start_step=state['step'];elapsed=state['elapsed'];best=state['best'];processed=state['processed'];supervised=state['supervised'];torch.set_rng_state(state['cpu_rng'].cpu())
  if device.type=='cuda':
   if state.get('cuda_rng') is None:raise RuntimeError('CUDA resume requires CUDA RNG state; CPU/MPS checkpoint conversion is not implicit')
   torch.cuda.set_rng_state_all(state['cuda_rng'])
  # Truncate uncommitted log rows if a crash happened before the matching checkpoint.
  for name in ('loss.jsonl','diagnostics.jsonl'):
   path=a.output/name
   if path.exists():path.write_text(''.join(line for line in path.read_text().splitlines(True) if json.loads(line)['step']<=start_step))
 else:
  a.output.mkdir(parents=True,exist_ok=False);(a.output/'protocol.json').write_text(json.dumps(protocol,indent=2));(a.output/'source').mkdir()
  import shutil
  for n in source_names:shutil.copy2(ROOT/n,a.output/'source'/n)
  h=hashlib.sha256()
  for n,v in model.state_dict().items():
   if 'rope.' not in n:h.update(n.encode());h.update(v.detach().cpu().numpy().tobytes())
  (a.output/'initialization.json').write_text(json.dumps(dict(common_parameter_sha256=h.hexdigest(),frequencies={n:m.frequency().detach().cpu().tolist() for n,m in model.named_modules() if isinstance(m,StudyRoPE)}),indent=2))
 sync(device);begin=time.perf_counter()
 for step in range(start_step+1,a.steps+1):
  model.train();x,y,docs=sampler.next(B,device);optimizer.zero_grad(set_to_none=True);value,n=token_loss(model,x,y,docs)
  if not torch.isfinite(value):raise RuntimeError('Nonfinite training loss')
  value.backward();ordinary_grad=torch.nn.utils.clip_grad_norm_(ordinary,1.,error_if_nonfinite=True);frequency_grad=torch.nn.utils.clip_grad_norm_(freq,1.,error_if_nonfinite=True)
  current_lr=a.lr*lr_multiplier(step,a.steps,a.warmup)
  for g in optimizer.param_groups:g['lr']=current_lr
  optimizer.step();processed+=B*T;supervised+=n
  if step==1 or step%a.eval_interval==0 or step==a.steps or step==a.stop_after:
   val,val_tokens=evaluate(model,dev,20261102,1 if a.tiny else 20,B,device);sync(device);wall=elapsed+time.perf_counter()-begin;new_best=val<best;best=min(best,val)
   row=dict(step=step,train_main_loss=value.item(),dev_main_loss=val,dev_scored_tokens=val_tokens,lr=current_lr,ordinary_grad_norm_before_clip=float(ordinary_grad),frequency_grad_norm_before_clip=float(frequency_grad),processed_train_tokens=processed,supervised_train_tokens=supervised,recorded_elapsed_seconds=wall,epoch=sampler.epoch)
   with (a.output/'loss.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   with (a.output/'diagnostics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,effective_frequencies={n:m.frequency().detach().cpu().tolist() for n,m in model.named_modules() if isinstance(m,StudyRoPE)}))+'\n')
   state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),sampler=sampler.state_dict(),step=step,elapsed=wall,best=best,processed=processed,supervised=supervised,cpu_rng=torch.get_rng_state(),cuda_rng=(torch.cuda.get_rng_state_all() if device.type=='cuda' else None),protocol=protocol)
   atomic_save(state,a.output/'checkpoint_latest.pt')
   if new_best:atomic_save(state,a.output/'checkpoint_best.pt')
   if step in (3000,10000,20000,30000,a.steps):atomic_save(state,a.output/f'checkpoint_step{step}.pt')
   (a.output/'status.json').write_text(json.dumps(dict(status='completed' if step==a.steps else 'running',step=step,best_dev=best)))
   print(json.dumps(row),flush=True)
  if step==a.stop_after:
   (a.output/'status.json').write_text(json.dumps(dict(status='stopped_for_resume_test',step=step)));break
 sync(device);(a.output/'invocation_timing.json').write_text(json.dumps(dict(wall_seconds=time.perf_counter()-begin,excludes='construction/corpus verification',includes='training, dev, log and all checkpoint writes during invocation')))
if __name__=='__main__':main()
