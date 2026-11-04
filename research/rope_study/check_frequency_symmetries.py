"""Read-only checkpoint diagnostic: joint frequency/QK basis symmetries."""
import argparse,copy,hashlib,json,time
from datetime import datetime,timezone
from pathlib import Path
import torch
from study_model import make_study_model
from corpus_sampler import digest

@torch.no_grad()
def permute_pairs(model,permutation):
 seen=set()
 for block in model.blocks:
  a=block.attention;D=a.head_dim;H=a.n_heads
  if a.n_kv_heads!=H:raise ValueError('Diagnostic currently covers MHA only')
  for linear in (a.W_q,a.W_k):
   linear.weight.copy_(linear.weight.reshape(H,D//2,2,-1)[:,permutation].reshape_as(linear.weight))
   if linear.bias is not None:linear.bias.copy_(linear.bias.reshape(H,D//2,2)[:,permutation].reshape_as(linear.bias))
  if a.qk_norm:
   for norm in (a.Q_norm,a.K_norm):norm.gamma.copy_(norm.gamma.reshape(D//2,2)[permutation].flatten())
  rope=a.rope;rope.base_frequency.copy_(rope.base_frequency[permutation])
  if id(rope.frequency_parameter) not in seen:
   seen.add(id(rope.frequency_parameter));rope.frequency_parameter.copy_(rope.frequency_parameter[permutation])
 return model

@torch.no_grad()
def reflect_pairs(model,indices):
 seen=set()
 for block in model.blocks:
  a=block.attention
  if a.rope.parameterization!='direct':raise ValueError('Negative frequency reflection requires direct parameterization')
  if a.n_kv_heads!=a.n_heads:raise ValueError('Diagnostic currently covers MHA only')
  for linear in (a.W_q,a.W_k):
   w=linear.weight.reshape(a.n_heads,a.head_dim//2,2,-1);w[:,indices,1,:]=-w[:,indices,1,:]
   if linear.bias is not None:
    b=linear.bias.reshape(a.n_heads,a.head_dim//2,2);b[:,indices,1]=-b[:,indices,1]
  p=a.rope.frequency_parameter
  if id(p) not in seen:seen.add(id(p));p[indices]=-p[indices]
 return model

@torch.no_grad()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
 if a.output.exists():raise FileExistsError('Preserve previous diagnostic')
 torch.set_num_threads(2);start=time.perf_counter()
 with a.checkpoint.open('rb') as handle:
  sha=hashlib.file_digest(handle,'sha256').hexdigest();handle.seek(0);ck=torch.load(handle,map_location='cpu',weights_only=True)
 protocol=ck['protocol'];root=Path(__file__).resolve().parent
 for name,expected in protocol['sources'].items():
  if digest(root/name)!=expected:raise RuntimeError('Training source mismatch')
 model=make_study_model(protocol['model'],protocol['seed'],**protocol['factors']);model.load_state_dict(ck['model'],strict=True);model.eval()
 generator=torch.Generator().manual_seed(20261103);x=torch.randint(protocol['model']['vocab_size'],(2,32),generator=generator);reference=model(x)
 permutation=torch.randperm(model.blocks[0].attention.head_dim//2,generator=generator)
 transformed=permute_pairs(copy.deepcopy(model),permutation);permutation_error=(reference-transformed(x)).abs().max().item();del transformed
 transformed=reflect_pairs(copy.deepcopy(model),torch.tensor([0,2,5]));reflection_error=(reference-transformed(x)).abs().max().item()
 tolerance=2e-5
 record=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),status='passed' if max(permutation_error,reflection_error)<=tolerance else 'requires_audit',checkpoint_snapshot_sha256=sha,checkpoint_step=ck['step'],source_sha256=digest(Path(__file__)),max_logit_difference={'joint_pair_permutation':permutation_error,'joint_pair_reflection_and_frequency_sign':reflection_error},absolute_tolerance=tolerance,synthetic_input_shape=list(x.shape),wall_seconds=time.perf_counter()-start,interpretation=['Pair permutation is a coordinate symmetry when Q/K projection rows, QK norm scales and frequencies are permuted together.','Frequency sign can be reversed with reflection of the corresponding Q/K coordinate; a negative direct frequency is not by itself invalid or evidence of damage.','Frequency-only perturbations with the backbone fixed are different and need not preserve predictions.','Parameter trajectories under the fixed chosen coordinates still describe optimization, but raw vector distance is not an invariant measure of learned function.'],limitations=['Numerical check on one partial MHA/direct checkpoint and synthetic inputs; not a quality or generalization measurement','Joint permutation equality has float32 summation error','Does not claim optimizer trajectories are invariant or that log parameters can represent negative frequencies'],sealed_data_accessed=False,checkpoint_modified=False)
 a.output.write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2));assert record['status']=='passed'
if __name__=='__main__':main()
