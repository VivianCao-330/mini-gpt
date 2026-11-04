"""Predeclared matched-suffix length evaluation after confirmation selection."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sealed_evaluation import gate
from corpus_sampler import digest
from study_model import make_study_model
ROOT=Path(__file__).resolve().parent

def matched_examples(tokens,offsets,contexts=(128,256,512,1024),suffix=64):
 result=[]
 for i,off in enumerate(offsets):
  a,b=off['start'],off['text_end']
  if b-a<max(contexts)+1:continue
  examples={}
  for T in contexts:
   examples[T]=(np.asarray(tokens[b-T-1:b-1],dtype=np.int64).copy(),np.asarray(tokens[b-suffix:b],dtype=np.int64).copy())
  assert all(np.array_equal(y,examples[contexts[0]][1]) for _,y in examples.values())
  result.append((i,examples))
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--execution',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--holdout',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps'],default='mps');a=p.parse_args();runs,_=gate(a.execution)
 if a.output.exists():raise FileExistsError('Length evaluation cannot overwrite results')
 chosen=[r for r in json.loads(a.selection.read_text()) if r['choice']=='final']
 if len(chosen)!=9 or {(r['method'],r['seed']) for r in chosen}!={(r['method'],r['seed']) for r in runs}:raise ValueError('Wrong fixed checkpoint set')
 for r in chosen:
  if digest(Path(r['checkpoint']))!=r['checkpoint_sha256']:raise RuntimeError('Checkpoint changed')
  for name,expected in r['protocol']['sources'].items():
   if digest(ROOT/name)!=expected:raise RuntimeError('Evaluation implementation changed')
 meta=json.loads((a.holdout/'holdout_manifest.json').read_text());offsetfile=a.holdout/'test_document_offsets.json';tokenfile=a.holdout/'test_tokens.uint16.bin'
 if digest(offsetfile)!=meta['offsets_sha256'] or digest(tokenfile)!=meta['tokens_sha256']:raise RuntimeError('Test data changed')
 tokens=np.memmap(tokenfile,dtype='<u2',mode='r');offsets=json.loads(offsetfile.read_text());examples=matched_examples(tokens,offsets)
 if not examples:raise RuntimeError('No eligible long documents; do not relax selection after seeing outcomes')
 a.output.mkdir(parents=True);torch.set_num_threads(4);device=torch.device(a.device);results=[];start=time.perf_counter()
 for r in chosen:
  protocol=r['protocol'];model=make_study_model(protocol['model'],r['seed'],**protocol['factors']).to(device);ck=torch.load(r['checkpoint'],map_location=device,weights_only=True);model.load_state_dict(ck['model'],strict=True);model.eval()
  with torch.no_grad():
   for T in (128,256,512,1024):
    losses=[]
    for i,by_context in examples:
     x,y=by_context[T];logits=model(torch.from_numpy(x)[None,:].to(device));value=F.cross_entropy(logits[0,-64:],torch.from_numpy(y).to(device)).item()
     if not np.isfinite(value):raise RuntimeError('Nonfinite length NLL')
     losses.append(dict(document=i,nll=value))
    results.append(dict(method=r['method'],seed=r['seed'],context=T,mean_nll=sum(x['nll'] for x in losses)/len(losses),eligible_documents=len(examples),scored_tokens_per_document=64,per_document=losses))
  (a.output/'length_results.json').write_text(json.dumps(dict(status='evaluating',runs=results),indent=2));print(r['method'],r['seed'],'done',flush=True);del ck,model
 (a.output/'length_results.json').write_text(json.dumps(dict(status='completed',runs=results,wall_seconds=time.perf_counter()-start,definition='All test documents with>=1025text tokens; same last64 text targets excluding EOS for all contexts',limitations=['Length-selected subset, not representative full test','1024 beyond training512; no positional interpolation applied','Means over equal64token suffixes, not whole-document loss','Three training seeds, eligible document count may be small']),indent=2))
if __name__=='__main__':main()
