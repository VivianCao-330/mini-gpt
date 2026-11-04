"""Predeclared raw and blind text exports after confirmation models are fixed."""
import argparse,collections,html,json,pickle,random,re,time
from pathlib import Path
import torch
from tokenizer import encode,build_vocab
from sealed_evaluation import gate
from corpus_sampler import digest
from study_model import make_study_model
from evaluation_tokenizer import load_locked_tokenizer
ROOT=Path(__file__).resolve().parent
PROMPTS=('Once upon a time','The little girl found','One day, a rabbit','Tom wanted to help his friend because','Lily opened the box and saw','The little dog was afraid, but','It started to rain, so','At the end of the day,')
SAMPLING_SEEDS=(2026,2027,2028)

def repetition(sequence,n=3):
 grams=[tuple(sequence[i:i+n]) for i in range(max(0,len(sequence)-n+1))]
 return (len(grams)-len(set(grams)))/len(grams) if grams else 0.

@torch.no_grad()
def sample_cached(model,prompt_ids,seed,max_new_tokens,eos,device):
 model.eval();generator=torch.Generator().manual_seed(seed);x=torch.tensor([prompt_ids],dtype=torch.long,device=device);logits,cache=model(x,use_cache=True);output=[]
 for step in range(max_new_tokens):
  last=logits[0,-1].detach().cpu().float()
  if not torch.isfinite(last).all():raise RuntimeError('Nonfinite generation logits')
  token=int(torch.multinomial(torch.softmax(last,dim=-1),1,generator=generator));output.append(token)
  if token==eos or step==max_new_tokens-1:break
  logits,cache=model(torch.tensor([[token]],device=device),past_key_values=cache,use_cache=True)
 return output

def main():
 p=argparse.ArgumentParser();p.add_argument('--execution',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps'],default='mps');a=p.parse_args();runs,state=gate(a.execution)
 if a.output.exists():raise FileExistsError('Refusing to overwrite generated-text evaluation')
 chosen=json.loads(a.selection.read_text());expected={(r['method'],r['seed'],choice) for r in runs for choice in ('final','dev_best')}
 if {(r['method'],r['seed'],r['choice']) for r in chosen}!=expected:raise ValueError('Checkpoint selection differs from fixed confirmation set')
 for r in chosen:
  if digest(Path(r['checkpoint']))!=r['checkpoint_sha256']:raise ValueError('Preselected checkpoint changed')
 merges,tokenizer_provenance=load_locked_tokenizer([r['protocol'] for r in chosen])
 vocab=build_vocab(merges);eos=256+len(merges);torch.set_num_threads(4);device=torch.device(a.device);a.output.mkdir(parents=True);records=[];begin=time.perf_counter()
 for r in chosen:
  protocol=r['protocol']
  for name,expected_sha in protocol['sources'].items():
   if digest(ROOT/name)!=expected_sha:raise RuntimeError('Generation implementation differs from training')
  model=make_study_model(protocol['model'],r['seed'],**protocol['factors']).to(device);ck=torch.load(r['checkpoint'],map_location=device,weights_only=True);model.load_state_dict(ck['model'],strict=True)
  for prompt in PROMPTS:
   ids=encode(prompt,merges)
   if len(ids)+128>protocol['context']:raise ValueError('Probe exceeds context; cached generation requires prescribed context')
   for seed in SAMPLING_SEEDS:
    generated=sample_cached(model,ids,seed,128,eos,device);ended=bool(generated and generated[-1]==eos);content=generated[:-1] if ended else generated;text=b''.join(vocab[t] for t in content).decode('utf-8',errors='replace');words=re.findall(r'\b\w+\b',text.casefold())
    records.append(dict(method=r['method'],training_seed=r['seed'],checkpoint_choice=r['choice'],checkpoint_step=r['step'],prompt=prompt,sampling_seed=seed,generated_token_ids=generated,continuation=text,ended_at_eos=ended,truncated_at_budget=not ended and len(generated)==128,generated_tokens=len(generated),token_trigram_repetition=repetition(content),word_trigram_repetition=repetition(words),replacement_characters=text.count('\ufffd')))
  (a.output/'raw_samples.json').write_text(json.dumps(dict(status='generating',samples=records),indent=2,ensure_ascii=False));print(r['method'],r['seed'],r['choice'],'generated',flush=True);del ck,model
 indices=list(range(len(records)));random.Random(20261104).shuffle(indices);mapping=[];s='<meta charset="utf-8"><title>Blind text review</title><style>body{font:17px system-ui;max-width:1000px;margin:40px auto;line-height:1.7}article{border:1px solid #ccc;padding:15px;margin:15px}pre{white-space:pre-wrap}</style><h1>匿名文本对比</h1><p>标签已打乱并隐藏模型/seed。全部样本保留；尚无人类偏好评分。</p>'
 for i,index in enumerate(indices):
  r=records[index];label=f'Sample {i+1:04d}';mapping.append(dict(label=label,raw_index=index,method=r['method'],training_seed=r['training_seed'],choice=r['checkpoint_choice'],sampling_seed=r['sampling_seed']));s+='<article><b>'+label+'</b><p>'+html.escape(r['prompt'])+'</p><pre>'+html.escape(r['continuation'])+'</pre></article>'
 (a.output/'blind_review.html').write_text(s);(a.output/'blind_mapping.json').write_text(json.dumps(mapping,indent=2));(a.output/'raw_samples.json').write_text(json.dumps(dict(status='completed',samples=records,tokenizer_provenance=tokenizer_provenance,wall_seconds=time.perf_counter()-begin,definition='All8prompts x3sampling seeds x18preselected checkpoints; temperature1, no top-k/p; CPU multinomial from model logits; ordinary cached inference; no MTP head',limitations=['Repetition diagnostics are not human preference scores','Byte token truncation can produce replacement characters','Same sampling seed does not produce same token sequence under different models','Blind export prepared, no actual blinded human evaluation performed']),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
