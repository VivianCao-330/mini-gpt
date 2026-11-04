"""Confirmation-only evaluation. Gate before opening any sealed test data."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from study_model import make_study_model
from corpus_sampler import digest
EXPECTED_METHODS={'fixed','lerope_style','original_random_layer_direct'}
EXPECTED_SEEDS={43,44,45}

def gate(execution_path):
 state=json.loads(Path(execution_path).read_text())
 if state['status']!='training_complete_test_still_sealed':raise RuntimeError('Test remains sealed: training/model selection is not complete')
 runs=[r for r in state['runs'] if r.get('stage')=='primary_confirmation' and r.get('status')=='completed']
 if len(runs)!=9 or {(r['method'],r['seed']) for r in runs}!={(m,s) for m in EXPECTED_METHODS for s in EXPECTED_SEEDS}:raise RuntimeError('Incomplete or unexpected confirmation set')
 return runs,state

@torch.no_grad()
def full_nll(model,tokens,ends,context,batch_size,device):
 model.eval();total=0.;count=0;doc_sums=np.zeros(len(ends));doc_counts=np.zeros(len(ends),dtype=np.int64)
 starts=list(range(0,len(tokens)-1,context))
 for first in range(0,len(starts),batch_size):
  batch=starts[first:first+batch_size];x=np.zeros((len(batch),context),dtype=np.int64);y=np.full_like(x,-100);docs=np.full_like(x,len(ends)+1);target_docs=np.zeros_like(x)
  for row,start in enumerate(batch):
   length=min(context,len(tokens)-1-start);positions=np.arange(start,start+length+1);ids=np.asarray(tokens[start:start+length+1],dtype=np.int64);groups=np.searchsorted(ends,positions,side='left')
   x[row,:length]=ids[:-1];y[row,:length]=ids[1:];docs[row,:length]=groups[:-1];target_docs[row,:length]=groups[1:];y[row,:length][groups[:-1]!=groups[1:]]=-100
  tx=torch.from_numpy(x).to(device);ty=torch.from_numpy(y).to(device);td=torch.from_numpy(docs).to(device);logits=model(tx,document_ids=td)
  values=F.cross_entropy(logits.flatten(0,1),ty.flatten(),ignore_index=-100,reduction='none').reshape(y.shape).cpu().double().numpy();valid=y!=-100
  if not np.isfinite(values[valid]).all():raise RuntimeError('Nonfinite evaluation values')
  total+=float(values[valid].sum());count+=int(valid.sum());doc_sums+=np.bincount(target_docs[valid],weights=values[valid],minlength=len(ends));doc_counts+=np.bincount(target_docs[valid],minlength=len(ends))
 expected=len(tokens)-len(ends)
 if count!=expected:raise AssertionError(f'Coverage mismatch: {count} vs {expected}')
 return dict(nll=total/count,perplexity=math.exp(total/count),scored_tokens=count,document_loss_sums=doc_sums.tolist(),document_scored_tokens=doc_counts.tolist())

def main():
 p=argparse.ArgumentParser();p.add_argument('--execution',type=Path,required=True);p.add_argument('--holdout',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps'],default='mps');a=p.parse_args()
 runs,state=gate(a.execution)
 if a.output.exists():raise FileExistsError('Evaluation output already exists; do not overwrite test results')
 # First fix all checkpoint choices/hashes. No test score participates in selection.
 chosen=[]
 for r in runs:
  folder=Path(r['output']);protocol=json.loads((folder/'protocol.json').read_text())
  for name,expected_sha in protocol['sources'].items():
   if digest(Path(__file__).resolve().parent/name)!=expected_sha:raise RuntimeError('Evaluation implementation differs from trained source: '+name)
  rows=[json.loads(x) for x in (folder/'loss.jsonl').read_text().splitlines()];best=min(rows,key=lambda x:x['dev_main_loss'])
  for choice,filename in [('final','checkpoint_latest.pt'),('dev_best','checkpoint_best.pt')]:
   path=folder/filename;ck=torch.load(path,map_location='cpu',weights_only=True)
   if ck['protocol']!=protocol:raise RuntimeError('Checkpoint protocol mismatch')
   if protocol['total_steps']!=state.get('confirmation_steps',72000):raise RuntimeError('Protocol budget differs from execution amendment')
   if choice=='final' and ck['step']!=state.get('confirmation_steps',72000):raise RuntimeError('Confirmation budget incomplete')
   if choice=='dev_best' and ck['step']!=best['step']:raise RuntimeError('Best model was not selected by development loss')
   chosen.append(dict(method=r['method'],seed=r['seed'],choice=choice,step=ck['step'],checkpoint=str(path),checkpoint_sha256=digest(path),protocol=protocol));del ck
 meta=json.loads((a.holdout/'holdout_manifest.json').read_text())
 for name,key in [('test_raw.jsonl','raw_sha256'),('test_tokens.uint16.bin','tokens_sha256'),('test_document_offsets.json','offsets_sha256')]:
  if digest(a.holdout/name)!=meta[key]:raise RuntimeError('Sealed data changed')
 tokens=np.memmap(a.holdout/'test_tokens.uint16.bin',dtype='<u2',mode='r');offsets=json.loads((a.holdout/'test_document_offsets.json').read_text());ends=np.array([r['text_end'] for r in offsets]);assert np.all(tokens[ends]==512)
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'checkpoint_selection.json').write_text(json.dumps(chosen,indent=2));torch.set_num_threads(4);device=torch.device(a.device);results=[];started=time.perf_counter()
 for r in chosen:
  if digest(Path(r['checkpoint']))!=r['checkpoint_sha256']:raise RuntimeError('Checkpoint changed after model selection')
  protocol=r['protocol'];model=make_study_model(protocol['model'],r['seed'],**protocol['factors']).to(device);ck=torch.load(r['checkpoint'],map_location=device,weights_only=True);model.load_state_dict(ck['model'],strict=True)
  result=full_nll(model,tokens,ends,protocol['context'],protocol['batch_size'],device);results.append(dict(method=r['method'],seed=r['seed'],choice=r['choice'],step=r['step'],**result));(a.output/'test_results.json').write_text(json.dumps(dict(status='evaluating',runs=results),indent=2));print(r['method'],r['seed'],r['choice'],result['nll'],flush=True);del model,ck
 (a.output/'test_results.json').write_text(json.dumps(dict(status='completed',runs=results,evaluation_wall_seconds=time.perf_counter()-started,device=a.device,execution_protocol_sha256=state['protocol_sha256'],test_tokens_sha256=meta['tokens_sha256'],definition='All test targets except first token per document; block-reset context, document attention masks; final+dev-best preselected before test scoring'),indent=2))
if __name__=='__main__':main()
