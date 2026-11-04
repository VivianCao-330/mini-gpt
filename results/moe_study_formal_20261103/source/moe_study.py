"""Budget-controlled MoE study. Default action writes the protocol, not training.
--stage pilot measures throughput; --stage train executes the preregistered runs.
model.py is never edited. Raw selected gate mass is preserved and monitored.
"""
import argparse
import csv
import json
import math
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from activation_experiments import initialize, fingerprint_parameters
from experiments import batch, digest, loss
from model import GPT, MoEFeedForward

ROOT = Path(__file__).resolve().parent
CONDITIONS = {}
for activation in ('relu', 'swiglu'):
    for variant, options in (
        ('dense_active', dict(use_moe=False, d_ff=864, moe_aux_weight=0)),
        ('dense_total', dict(use_moe=False, d_ff=1440, moe_aux_weight=0)),
        ('moe_aux0', dict(use_moe=True, d_ff=288, moe_aux_weight=0)),
        ('moe_aux01', dict(use_moe=True, d_ff=288, moe_aux_weight=0.01)),
    ):
        CONDITIONS[f'{variant}_{activation}'] = dict(activation=activation, **options)


def config_for(name):
    return dict(vocab_size=513, d_model=128, n_heads=4, n_layers=2,
                use_rope=True, ffn_bias=False, mtp_block_num=0,
                use_checkpoint=False, num_selectable_experts=4,
                num_shared_experts=1, top_k=2, **CONDITIONS[name])


def budget(config):
    d, f = config['d_model'], config['d_ff']
    expert_params = 3*d*((2*f)//3) if config['activation']=='swiglu' else 2*d*f
    moe = config['use_moe']
    active = expert_params*(3 if moe else 1)
    total = expert_params*(5 if moe else 1)
    router = d*4 if moe else 0
    return dict(ffn_parameters_per_layer=total, active_ffn_parameters_per_token_layer=active,
                router_parameters_per_layer=router,
                approximate_ffn_forward_flops_per_token_layer=2*(active+router))


def protocol():
    return dict(
        purpose='Separate active-FFN budget, total capacity, activation, and load-balancing effects.',
        stage_order=['pilot: fresh 200-step runs; excluded from quality conclusions',
                     'train: 12000 fresh steps per condition and seed',
                     'final: report split once per completed checkpoint'],
        conditions={k:dict(config=config_for(k), budget=budget(config_for(k))) for k in CONDITIONS},
        seeds=[42,43,44], steps=12000, batch_size=8, context_length=128,
        tokens_per_run=12288000, optimizer='AdamW; betas=(0.9,0.999); weight_decay=0.01',
        schedule=dict(peak_lr=3e-4, end_lr=3e-5, warmup_steps=500, decay='cosine'),
        gradient_clip=1.0, development_interval=500,
        splits=dict(train='Existing train_tokens.pt; paired random starts within each seed.',
                    development='First half of existing validation corpus; fixed, evenly spaced 129-token segments; 16384 next-token targets.',
                    report='Second half of existing validation corpus; nonoverlapping 129-token segments, supplying 128 targets each; only final training checkpoints.',
                    limitation='Contiguous portions are disjoint token ranges, not verified document-disjoint or independent test data. Existing validation corpus has been used before.'),
        primary_comparisons=['moe_aux01 vs moe_aux0 within activation: balancing coefficient effect',
                             'moe_aux01 vs dense_active within activation: more capacity at matched active FFN matrix budget',
                             'moe_aux01 vs dense_total within activation: sparse vs dense at matched total FFN matrix budget',
                             'SwiGLU vs ReLU within architecture: equal FFN matrix parameter counts'],
        endpoints=['Final-step report cross-entropy: mean and sample SD across three seeds.',
                   'Per-seed paired loss differences; no significance claim based on three seeds.',
                   'Development and fixed training-probe curves by tokens, estimated FLOPs and measured training time.',
                   'Per-layer routing per 500-step interval: counts, load CV, entropy, near-idle experts, selected gate mass.',
                   'Training throughput, total parameters, process peak RSS; RSS is not tensor-only or GPU memory.'],
        routing_definition='All-expert softmax then top-k without renormalization; shared expert unweighted. Monitor selected probability mass as a scaling confound.',
        interpretation_limits=['FFN budgets match exactly; routing, attention, optimizer, dispatch and communication are not all equal.',
                               'Single common learning rate is a controlled setting, not separately optimized for each architecture.',
                               'No MTP, expert-count sweep, top-k sweep or shared-expert removal in the primary study.',
                               'No early stopping; do not select winners from pilot or report-split results.'],
        extension_rule='If development loss is still improving materially over the final 2000 steps, report undertraining and preregister a separate equal-budget longer run for all conditions; do not extend only favorable runs.')


class Recorder:
    def __init__(self, model):
        self.rows = {}; self.handles=[]
        for name,module in model.named_modules():
            if isinstance(module, MoEFeedForward):
                self.handles.append(module.router.register_forward_hook(self.hook(name,module.top_k)))
    def hook(self,name,k):
        @torch.no_grad()
        def capture(module,inputs,logits):
            if not module.training: return
            p=logits.detach().float().softmax(-1)
            values,ids=p.topk(k,-1)
            counts=(ids.unsqueeze(-1)==torch.arange(p.shape[-1], device=p.device)).sum((0,1))
            if name not in self.rows:
                self.rows[name]=dict(tokens=0,counts=torch.zeros_like(counts),probs=torch.zeros_like(p.sum(0)),mass=0.)
            r=self.rows[name];r['tokens']+=len(p);r['counts']+=counts;r['probs']+=p.sum(0);r['mass']+=values.sum()
        return capture
    def take(self):
        result={}
        for name,r in self.rows.items():
            load=r['counts'].float()/r['counts'].sum()
            result[name]=dict(tokens=r['tokens'], counts=r['counts'].cpu().tolist(),load=load.cpu().tolist(),
                              importance=(r['probs']/r['tokens']).cpu().tolist(),
                              load_cv=(load.std(unbiased=False)/load.mean()).item(),
                              normalized_load_entropy=(-(load*load.clamp_min(1e-12).log()).sum()/math.log(len(load))).item(),
                              near_idle_experts=int((load<0.01).sum()),
                              selected_gate_mass=float(r['mass']/r['tokens']))
        self.rows={};return result
    def close(self):
        for h in self.handles:h.remove()


def split_windows(ids, context=128, count=None):
    width=context+1
    chunks=ids[:(len(ids)//width)*width].reshape(-1,width)
    if count is not None:
        if len(chunks)<count:raise ValueError('Not enough validation chunks')
        chunks=chunks[torch.linspace(0,len(chunks)-1,count).long()]
    # Each segment supplies 128 targets; inputs stay within their own split.
    return [(chunk[:, :-1],chunk[:,1:]) for chunk in chunks.split(8)]


def evaluate(model,windows,device):
    model.eval();total=0.;tokens=0
    with torch.no_grad():
        for x,y in windows:
            n=y.numel();total+=loss(model,x.to(device),y.to(device)).item()*n;tokens+=n
    return total/tokens


def lr_at(step,steps,warmup=500):
    warmup=min(warmup,max(1,steps//10))
    if step<=warmup:return 3e-4*step/warmup
    return 3e-5+(3e-4-3e-5)*0.5*(1+math.cos(math.pi*(step-warmup)/(steps-warmup)))


def worker(args):
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True, warn_only=(args.device=='mps'));torch.manual_seed(args.seed)
    if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS is unavailable')
    device=torch.device(args.device)
    out=args.output/f'{args.condition}_seed{args.seed}';out.mkdir(parents=True,exist_ok=False)
    config=config_for(args.condition);model=GPT(**config);initialize(model,args.seed);model=model.to(device)
    data=[torch.load(ROOT/'data'/f'{s}_tokens.pt',weights_only=True) for s in ('train','validation')]
    for ids in data:
        if ids.ndim!=1 or ids.dtype!=torch.long or ids.min()<0 or ids.max()>=513:raise ValueError('Invalid corpus')
    midpoint=len(data[1])//2
    development=split_windows(data[1][:midpoint],count=128)
    train_probe=split_windows(data[0],count=128)
    initial=evaluate(model,development,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    rng=torch.Generator().manual_seed(args.seed+1);recorder=Recorder(model)
    sampling=dict(batch_size=8,context_length=128)
    steps=args.steps if args.steps is not None else (200 if args.stage=='pilot' else 12000)
    interval=min(steps,50 if args.stage=='pilot' else 500)
    manifest=dict(config=config,condition=args.condition,seed=args.seed,stage=args.stage,
                  steps=steps,tokens_per_step=1024,parameters=sum(p.numel() for p in model.parameters()),
                  common_initial_sha256=fingerprint_parameters(model,common_only=True),
                  budget=budget(config),initial_dev_loss=initial,status='running',
                  source_sha256={n:digest(ROOT/n) for n in ('model.py','moe_study.py','experiments.py','activation_experiments.py')},
                  data_sha256={n:digest(ROOT/'data'/f'{n}_tokens.pt') for n in ('train','validation')},
                  environment=dict(torch=str(torch.__version__),python=platform.python_version(),device=args.device,threads=args.threads,determinism=('warn_only' if args.device=='mps' else 'strict')))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    elapsed_train=0.;wall_start=time.perf_counter();last_dev=initial;last_train=None
    with (out/'curve.jsonl').open('x') as curve,(out/'routing.jsonl').open('x') as routes,(out/'loss.csv').open('x',newline='') as csvfile:
        csv_writer=csv.DictWriter(csvfile,fieldnames=['step','tokens','train_loss','train_eval_loss','val_loss','aux_loss','total_loss','gradient_norm','lr','train_seconds','elapsed_seconds'])
        csv_writer.writeheader()
        for step in range(1,steps+1):
            model.train();x,y=batch(data[0],sampling,rng,device)
            if args.device=='mps':torch.mps.synchronize()
            tick=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for g in optimizer.param_groups:g['lr']=lr_at(step,steps)
            value,parts=loss(model,x,y,return_parts=True)
            if not torch.isfinite(value):raise RuntimeError('Nonfinite loss')
            value.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if args.device=='mps':torch.mps.synchronize()
            elapsed_train+=time.perf_counter()-tick
            if step%interval==0 or step==steps:
                stats=recorder.take();routes.write(json.dumps(dict(step=step,layers=stats))+'\n');routes.flush()
                last_dev=evaluate(model,development,device);last_train=evaluate(model,train_probe,device)
                row=dict(step=step,tokens=step*1024,train_probe_loss=last_train,dev_loss=last_dev,
                         batch_main_loss=parts['main_loss'].item(),aux_loss=parts['moe_aux_loss'].item(),
                         total_loss=value.item(),gradient_norm=norm.item(),lr=optimizer.param_groups[0]['lr'],train_seconds=elapsed_train)
                curve.write(json.dumps(row)+'\n');curve.flush()
                csv_writer.writerow(dict(step=step,tokens=step*1024,train_loss=parts['main_loss'].item(),train_eval_loss=last_train,val_loss=last_dev,aux_loss=parts['moe_aux_loss'].item(),total_loss=value.item(),gradient_norm=norm.item(),lr=optimizer.param_groups[0]['lr'],train_seconds=elapsed_train,elapsed_seconds=time.perf_counter()-wall_start));csvfile.flush()
                print(args.condition,args.seed,step,round(last_dev,4),flush=True)
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=config,step=step,
                                torch_rng_state=torch.get_rng_state(),train_rng_state=rng.get_state()),out/'checkpoint.pt')
    recorder.close()
    # Match prior suites: fixed prompts and sampling seed; qualitative only.
    import pickle
    from tokenizer import encode, build_vocab
    from generate import generate
    with (ROOT/'data/bpe_merges.pkl').open('rb') as f: merges=pickle.load(f)
    vocab=build_vocab(merges);eos=256+len(merges);model.eval();samples=[]
    for prompt in ('Once upon a time','The little girl found','One day, a rabbit'):
        torch.manual_seed(2026)
        ids=generate(model,torch.tensor([encode(prompt,merges)],device=device),100,128,eos)[0].tolist()
        samples.append(dict(prompt=prompt,seed=2026,text=b''.join(vocab[i] for i in ids if i!=eos).decode('utf-8',errors='replace')))
    (out/'samples.json').write_text(json.dumps(samples,indent=2))
    report_loss=None
    if args.stage=='train':report_loss=evaluate(model,split_windows(data[1][midpoint:]),device)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    manifest.update(status='completed',final_dev_loss=last_dev,final_train_probe_loss=last_train,
                    report_loss=report_loss,train_seconds=elapsed_train,
                    tokens_per_second=steps*1024/elapsed_train,peak_process_rss_mib=rss,
                    checkpoint_sha256=digest(out/'checkpoint.pt'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=['plan','pilot','train'],default='plan')
    p.add_argument('--condition',choices=list(CONDITIONS))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    a=p.parse_args()
    if a.steps is not None and a.steps<1:p.error('steps must be positive')
    if a.threads<1:p.error('threads must be positive')
    if a.condition:
        if a.stage=='plan':p.error('worker requires pilot or train stage')
        worker(a);return
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'protocol.json').write_text(json.dumps(protocol(),indent=2))
    if a.stage=='plan':print('Protocol written:',a.output/'protocol.json');return
    source=a.output/'source';source.mkdir()
    for n in ('model.py','moe_study.py','experiments.py','activation_experiments.py','summarize_moe_study.py'):shutil.copy2(ROOT/n,source/n)
    summaries=[]
    for seed in ([42] if a.stage=='pilot' else [42,43,44]):
        for condition in CONDITIONS:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--output',str(a.output.resolve()),'--stage',a.stage,
                 '--condition',condition,'--seed',str(seed),'--threads',str(a.threads),'--device',a.device]
            if a.steps is not None:cmd+=['--steps',str(a.steps)]
            with (a.output/f'{condition}_seed{seed}.log').open('x') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
            row=json.loads((a.output/f'{condition}_seed{seed}'/'manifest.json').read_text());summaries.append(row)
            print(condition,seed,'completed',round(row['train_seconds'],2),'training seconds',flush=True)
    for seed in {r['seed'] for r in summaries}:
        if len({r['common_initial_sha256'] for r in summaries if r['seed']==seed})!=1:raise RuntimeError('Common initial weights differ')
    (a.output/'summary.json').write_text(json.dumps(summaries,indent=2))
    with (a.output/'summary.csv').open('x',newline='') as f:
        keys=['condition','seed','stage','steps','parameters','initial_dev_loss','final_train_probe_loss','final_dev_loss','report_loss','train_seconds','tokens_per_second','peak_process_rss_mib','checkpoint_sha256']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(summaries)
    if a.stage=='train':
        from summarize_moe_study import summarize
        summarize(a.output)
    if a.stage=='pilot':
        estimate=sum(r['train_seconds']/r['steps']*12000*3 for r in summaries)
        (a.output/'runtime-estimate.json').write_text(json.dumps(dict(training_only_hours=estimate/3600,
            note=f'Extrapolated from short {a.device} pilot; excludes evaluation, checkpointing, startup, and thermal/load changes.'),indent=2))
        print('Estimated full-study training-only hours:',round(estimate/3600,2),flush=True)

if __name__=='__main__':main()
