"""Counterbalanced synthetic continuation probe, with near-answer positive controls."""
import argparse,json,pickle,time,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizer import encode
from sealed_evaluation import gate
from corpus_sampler import digest
from study_model import make_study_model
from evaluation_tokenizer import load_locked_tokenizer
ROOT=Path(__file__).resolve().parent
ANSWERS=('apple','lemon','peach','plum')

def selected_final_checkpoints(selection,runs):
 chosen=[r for r in selection if r['choice']=='final']
 expected={(r['method'],r['seed']) for r in runs}
 if len(chosen)!=len(runs) or {(r['method'],r['seed']) for r in chosen}!=expected:
  raise ValueError('Wrong preselected confirmation checkpoint set')
 for r in chosen:
  if r['step']!=next(e.get('steps',72000) for e in runs if (e['method'],e['seed'])==(r['method'],r['seed'])):raise ValueError('Incomplete confirmation budget')
  if digest(Path(r['checkpoint']))!=r['checkpoint_sha256']:raise RuntimeError('Preselected checkpoint changed')
  for name,expected_sha in r['protocol']['sources'].items():
   if digest(ROOT/name)!=expected_sha:raise RuntimeError('Probe implementation differs from training')
 return chosen

def cases():
 output=[]
 for gold_index,gold in enumerate(ANSWERS):
  others=[x for x in ANSWERS if x!=gold]
  for count in (0,4,16,64):
   for position in ('start','middle','end'):
    fillers=[f"{('Tom','Max','Jane')[i%3]}'s basket held this fruit: {others[i%3]}. The dog rested near the gate." for i in range(count)]
    index={'start':0,'middle':count//2,'end':count}[position];segments=fillers[:index]+[f"Lily's basket held this fruit: {gold}."]+fillers[index:]
    prompt='\n'.join(segments)+"\nLily's basket held this fruit:\n"
    output.append(dict(id=f'{gold}_{count}_{position}',gold=gold,gold_index=gold_index,distractor_records=count,needle_position=position,prompt=prompt))
 return output

@torch.no_grad()
def candidate_scores(model,prompt,merges,device):
 prefix=encode(prompt,merges);scores=[];answer_lengths=[]
 for answer in ANSWERS:
  full=encode(prompt+answer,merges)
  if full[:len(prefix)]!=prefix:raise ValueError('Tokenizer prompt boundary is not preserved')
  continuation=full[len(prefix):];answer_lengths.append(len(continuation));x=torch.tensor([full[:-1]],dtype=torch.long,device=device);target=torch.tensor(continuation,dtype=torch.long,device=device);logits=model(x)
  scores.append(F.cross_entropy(logits[0,-len(continuation):],target,reduction='sum').item())
 if not all(math.isfinite(v) for v in scores):raise RuntimeError('Nonfinite probe score')
 if answer_lengths!=[3,3,3,3]:raise ValueError('Candidate lengths no longer equal; change requires new protocol')
 return scores,len(prefix)

def main():
 p=argparse.ArgumentParser();p.add_argument('--execution',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps'],default='mps');a=p.parse_args();runs,state=gate(a.execution)
 if a.output.exists():raise FileExistsError('Refusing to overwrite retrieval probe')
 chosen=selected_final_checkpoints(json.loads(a.selection.read_text()),runs)
 a.output.mkdir(parents=True);torch.set_num_threads(4);device=torch.device(a.device)
 merges,tokenizer_provenance=load_locked_tokenizer([r['protocol'] for r in chosen])
 records=[];started=time.perf_counter();spec=cases();(a.output/'probe_cases.json').write_text(json.dumps(spec,indent=2))
 for run in chosen:
  if digest(Path(run['checkpoint']))!=run['checkpoint_sha256']:raise RuntimeError('Checkpoint changed after selection')
  ck=torch.load(run['checkpoint'],map_location=device,weights_only=True);protocol=run['protocol']
  if ck['protocol']!=protocol or ck['step']!=run['step']:raise RuntimeError('Checkpoint identity differs from selection')
  model=make_study_model(protocol['model'],run['seed'],**protocol['factors']).to(device);model.load_state_dict(ck['model'],strict=True);model.eval();cache={};rows=[]
  for case in spec:
   if case['prompt'] not in cache:cache[case['prompt']]=candidate_scores(model,case['prompt'],merges,device)
   scores,n=cache[case['prompt']];needle_end=case['prompt'].index(f"Lily's basket held this fruit: {case['gold']}.\n")+len(f"Lily's basket held this fruit: {case['gold']}.\n");distance=n-len(encode(case['prompt'][:needle_end],merges));prediction=int(np.argmin(scores));rows.append(dict(id=case['id'],gold=case['gold'],distractor_records=case['distractor_records'],needle_position=case['needle_position'],context_tokens=n,tokens_after_needle=distance,answer_nll=scores,prediction=ANSWERS[prediction],correct=prediction==case['gold_index'],tied_candidates=sum(abs(x-min(scores))<1e-8 for x in scores)))
  controls=[r for r in rows if r['distractor_records']==0 and r['needle_position']=='end'];near=sum(r['correct'] for r in controls)/len(controls)
  records.append(dict(method=run['method'],seed=run['seed'],checkpoint_sha256=run['checkpoint_sha256'],checkpoint_step=run['step'],near_control_accuracy=near,passes_descriptive_near_control=near>=.75,interpretation='Exploratory only. If near-control fails, distant failure cannot isolate positional limitations; 4 controls are not a statistical test.',rows=rows));(a.output/'retrieval_results.json').write_text(json.dumps(dict(status='evaluating',runs=records),indent=2));print(run['method'],run['seed'],'near',near,flush=True);del model,ck
 (a.output/'retrieval_results.json').write_text(json.dumps(dict(status='completed',runs=records,tokenizer_provenance=tokenizer_provenance,wall_seconds=time.perf_counter()-started,metric='Four equal3token candidate continuation NLLs; balanced gold words; 25% random-choice baseline',limitations=['Synthetic task not trained explicitly','Near control has only4 unique cases','No conclusion from below-control performance','Prompt lengths vary; report actual token distances, not nominal record count']),indent=2))
if __name__=='__main__':main()
