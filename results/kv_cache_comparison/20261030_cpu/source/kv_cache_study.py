"""CPU cache experiment: correctness, isolated-process timing and peak RSS."""
import argparse, csv, hashlib, json, platform, resource, statistics, subprocess, sys, time
from pathlib import Path
import torch
from model import GPT

OUT = Path('results/kv_cache_comparison/20261030_cpu')
torch.set_num_threads(4)

def build(kv, window):
    torch.manual_seed(42)
    m = GPT(vocab_size=513, d_model=128, n_heads=4, n_kv_heads=kv,
            d_ff=512, n_layers=4, sliding_window=window)
    return m.eval()

@torch.inference_mode()
def correctness():
    records=[]
    for kv in (4, 2):
      for window in (None, 1, 8):
       for rope in (True, False):
        for norm in (False, True):
         model=build(kv,window)
         for b in model.blocks:
          b.attention.use_rope=rope
          if norm:
           from model import RMSNorm
           b.attention.qk_norm=True
           b.attention.Q_norm=RMSNorm(32)
           b.attention.K_norm=RMSNorm(32)
         gen=torch.Generator().manual_seed(123)
         tokens=torch.randint(0,513,(1,31),generator=gen)
         expected=model(tokens)
         cache=None; outputs=[]
         for start,end in ((0,3),(3,11),(11,12),(12,23),(23,31)):
          logits,cache=model(tokens[:,start:end],past_key_values=cache,use_cache=True)
          outputs.append(logits)
          for c in cache:
           assert c['next_position']==end
           assert c['start_position']+c['k'].shape[2]==end
           assert c['k'].shape[2]==(end if window is None else min(window-1,end))
         err=(torch.cat(outputs,1)-expected).abs().max().item()
         assert torch.allclose(torch.cat(outputs,1),expected,atol=1e-5,rtol=1e-5), (kv,window,rope,norm,err)
         records.append(dict(kv_heads=kv,window=window,rope=rope,qk_norm=norm,max_abs_error=err))
    return records

@torch.inference_mode()
def run(model,prompt,n,mode):
    tokens=prompt.clone(); cache=None; peak_cache=0
    t0=time.perf_counter()
    if mode=='uncached': logits=model(tokens)
    else: logits,cache=model(tokens,use_cache=True)
    prefill=time.perf_counter()-t0
    decode_start=time.perf_counter()
    for i in range(n):
        nxt=logits[:,-1,:].argmax(-1,keepdim=True)
        tokens=torch.cat((tokens,nxt),dim=1)
        if cache is not None:
            peak_cache=max(peak_cache,sum(c['k'].numel()*c['k'].element_size()+c['v'].numel()*c['v'].element_size() for c in cache))
        if i+1<n:
            if mode=='uncached': logits=model(tokens)
            else: logits,cache=model(nxt,past_key_values=cache,use_cache=True)
    decode=time.perf_counter()-decode_start
    return tokens, prefill,decode,peak_cache

def child(kv,prompt_len,n,mode):
    window=32 if mode in ('bounded','sliding_reference') else None
    model=build(kv,window)
    prompt=torch.randint(0,513,(1,prompt_len),generator=torch.Generator().manual_seed(1000+prompt_len))
    actual_mode='uncached' if mode=='sliding_reference' else mode
    run(model,prompt,2,actual_mode)
    rows=[]
    for _ in range(3):
      out,prefill,decode,cache=run(model,prompt,n,actual_mode)
      rows.append((prefill,decode))
    total=[a+b for a,b in rows]
    return dict(kv_heads=kv, prompt_tokens=prompt_len, generated_tokens=n, mode=mode,
                window=window, prefill_seconds=statistics.median(x[0] for x in rows),
                decode_seconds=statistics.median(x[1] for x in rows),
                total_seconds=statistics.median(total),
                decode_tokens_per_second=n/statistics.median(x[1] for x in rows),
                end_to_end_tokens_per_second=n/statistics.median(total),
                retained_kv_bytes=cache, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                repeats=3, output_sha256=hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest())

def main():
 p=argparse.ArgumentParser(); p.add_argument('--child',nargs=4); args=p.parse_args()
 if args.child:
  k,pl,n,mode=args.child; print(json.dumps(child(int(k),int(pl),int(n),mode))); return
 OUT.mkdir(parents=True,exist_ok=True)
 checks=correctness(); (OUT/'correctness.json').write_text(json.dumps(checks,indent=2))
 rows=[]
 for kv in (4,2):
  for prompt in (32,128):
   for n in (16,64):
    for mode in ('uncached','full_cache','sliding_reference','bounded'):
     cmd=[sys.executable,'-B',__file__,'--child',str(kv),str(prompt),str(n),mode]
     row=json.loads(subprocess.check_output(cmd,text=True)); rows.append(row)
     print(kv,prompt,n,mode,round(row['total_seconds'],4),flush=True)
 for kv in (4,2):
  for prompt in (32,128):
   for n in (16,64):
    group={r['mode']:r for r in rows if (r['kv_heads'],r['prompt_tokens'],r['generated_tokens'])==(kv,prompt,n)}
    assert group['uncached']['output_sha256']==group['full_cache']['output_sha256']
    assert group['sliding_reference']['output_sha256']==group['bounded']['output_sha256']
 with (OUT/'measurements.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader();writer.writerows(rows)
 (OUT/'environment.json').write_text(json.dumps(dict(device='cpu',pytorch=torch.__version__,python=platform.python_version(),platform=platform.platform(),threads=4,dtype='float32',batch_size=1,seed=42,model='randomly initialized GPT, d_model=128, n_heads=4, d_ff=512, layers=4, vocabulary=513', prompt_seed='1000 + prompt length', sampling='greedy',warmup='one 2-token generation per process',repeats=3,rss_note='macOS process peak resident set includes model, runtime and warmup; not incremental generation memory',timing_note='decode includes selection of all tokens, and forward calls for all except final token; end-to-end includes prefill',semantics='bounded uses sliding window 32 and is compared with uncached sliding-window reference; full history and sliding window need not generate identical text'),indent=2))
 print('Completed',len(rows),'measurements',flush=True)
if __name__=='__main__': main()
