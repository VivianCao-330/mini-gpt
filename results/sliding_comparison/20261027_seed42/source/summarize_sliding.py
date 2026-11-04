"""Verify full/sliding attention runs and render recorded CSV losses."""
import argparse,csv,html,json,math
from pathlib import Path
import torch
from model import GPT
from experiments import batch,digest,loss

FIELDS=('vocab_size','d_model','n_heads','d_ff','n_layers','use_rope','activation','ffn_bias','tied_embedding','qk_norm','use_ffn_norm','sliding_window')

def summarize(suite):
    suite=Path(suite);root=Path(__file__).resolve().parent
    protocol=json.loads((suite/'protocol.json').read_text());torch.set_num_threads(protocol['threads'])
    for name,sha in protocol['source_sha256'].items():
        assert digest(suite/'source'/name)==sha,name
    assert digest(root/'model.py')==protocol['source_sha256']['model.py'],'Restore the archived model source for verification.'
    ids=torch.load(root/'data/validation_tokens.pt',map_location='cpu',weights_only=True)
    assert digest(root/'data/validation_tokens.pt')==protocol['data_sha256']['validation_tokens.pt']
    summaries=[];logs={};manifests=[];states=[];configs=[]
    for name in ('full','window_32','window_64','window_128'):
        folder=suite/f'{name}_seed{protocol["seed"]}'
        manifest=json.loads((folder/'manifest.json').read_text());manifests.append(manifest)
        assert manifest['status']=='completed'
        assert manifest['data_sha256']==protocol['data_sha256']
        assert manifest['source_sha256']==protocol['source_sha256']
        assert digest(folder/'checkpoint.pt')==manifest['checkpoint_sha256']
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        config=checkpoint['config'];configs.append({k:v for k,v in config.items() if k != 'sliding_window'})
        assert config==manifest['config'] and checkpoint['step']==protocol['steps']
        states.append(checkpoint['train_rng_state'].clone())
        model=GPT(**{k:config[k] for k in FIELDS});model.load_state_dict(checkpoint['model'],strict=True);model.eval()
        assert model.embedding.weight is not model.lm_head.weight
        assert sum(p.numel() for p in model.parameters())==manifest['parameters']==14_571_648
        for block in model.blocks:
            assert block.attention.sliding_window==config['sliding_window']
            assert block.attention.qk_norm is False and block.use_ffn_norm is True
        with (folder/'loss.csv').open() as f: rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        expected=sorted({1,protocol['steps'],*range(protocol['eval_interval'],protocol['steps']+1,protocol['eval_interval'])})
        assert [int(r['step']) for r in rows]==expected
        assert all(math.isfinite(v) for r in rows for v in r.values())
        rng=torch.Generator().manual_seed(manifest['validation_seed'])
        with torch.no_grad():
            verified=sum(loss(model,*batch(ids,config,rng,'cpu')).item() for _ in range(config['eval_batches']))/config['eval_batches']
        assert abs(verified-rows[-1]['val_loss'])<1e-7
        last=rows[-1];best=min(rows,key=lambda r:r['val_loss']);logs[name]=rows
        summaries.append(dict(condition=name,sliding_window=config['sliding_window'],steps=int(last['step']),parameters=manifest['parameters'],
                              final_train_minibatch=last['train_loss'],final_train_eval=last['train_eval_loss'],
                              final_val=last['val_loss'],best_recorded_val=best['val_loss'],best_step=int(best['step']),
                              val_perplexity=math.exp(last['val_loss']),elapsed_seconds=last['elapsed_seconds'],
                              checkpoint_verified=True))
        del checkpoint,model
    assert all(c==configs[0] for c in configs)
    assert all(torch.equal(state,states[0]) for state in states)
    assert len({m['common_initial_sha256'] for m in manifests})==1
    baseline=next(r['final_val'] for r in summaries if r['condition']=='full')
    for r in summaries:r['delta_val_vs_baseline']=r['final_val']-baseline
    with (suite/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]),lineterminator='\n');w.writeheader();w.writerows(summaries)
    (suite/'verification.json').write_text(json.dumps(dict(checkpoints='hashes, strict loads, final validation losses verified',
        attention_windows='verified after checkpoint reload',identical_common_initial_parameters=True,
        matching_configs_except_window=True,matching_final_training_sampler_states=True,runs=summaries),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=suite/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for name,rows in logs.items():
        for ax,key in zip(axes,('train_eval_loss','val_loss')):
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',ms=3,label=name)
    for ax,title in zip(axes,('Fixed training windows','Fixed validation windows')):
        ax.set(xlabel='Optimizer step',ylabel='Cross entropy (nats/token)',title=title);ax.grid(alpha=.2);ax.legend()
    fig.suptitle(f'Causal vs sliding attention · context 128 · ReLU baseline · seed {protocol["seed"]}')
    fig.savefig(figures/'loss.png',dpi=180);fig.savefig(figures/'loss.svg');plt.close(fig)
    # Full causal and W=128 mask the same keys at all T <= 128.
    max_loss_difference=max(abs(left[k]-right[k]) for left,right in zip(logs['full'],logs['window_128'])
                            for k in ('step','train_loss','train_eval_loss','val_loss'))
    ckpt_a=torch.load(suite/f'full_seed{protocol["seed"]}'/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
    ckpt_b=torch.load(suite/f'window_128_seed{protocol["seed"]}'/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
    identical_weights=all(torch.equal(ckpt_a['model'][key],ckpt_b['model'][key]) for key in ckpt_a['model'])
    del ckpt_a,ckpt_b
    verification=json.loads((suite/'verification.json').read_text())
    verification['full_vs_window_128']={'max_absolute_logged_loss_difference':max_loss_difference,
                                       'final_checkpoint_tensors_bitwise_equal':identical_weights}
    (suite/'verification.json').write_text(json.dumps(verification,indent=2))
    table=''.join(f'<tr><td>{r["condition"]}</td><td>{r["sliding_window"]}</td><td>{r["parameters"]:,}</td><td>{r["final_train_eval"]:.5f}</td><td>{r["final_val"]:.5f}</td><td>{r["delta_val_vs_baseline"]:+.5f}</td></tr>' for r in summaries)
    samples=''
    for name in ('full','window_32','window_64','window_128'):
        samples+=f'<h3>{name}</h3>'
        for r in json.loads((suite/f'{name}_seed{protocol["seed"]}'/'samples.json').read_text()):
            samples+=f'<p><b>{html.escape(r["prompt"])}</b></p><pre>{html.escape(r["text"])}</pre>'
    report=f'''<!doctype html><meta charset="utf-8"><title>Sliding-window comparison</title>
<style>body{{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui}}td,th{{border:1px solid #ddd;padding:8px}}table{{border-collapse:collapse}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:14px}}</style>
<h1>mini-gpt: full causal vs sliding-window attention</h1><p>Four actual fresh CPU runs: {protocol['steps']} updates each, seed {protocol['seed']}. ReLU FFN width 1536 with biases; untied embeddings; Q/K norm off; FFN norm on; RoPE on; batch 4, context 128; AdamW lr 0.0003, decay 0.01.</p>
<table><tr><th>Condition</th><th>Window</th><th>Parameters</th><th>Train eval</th><th>Validation</th><th>Δ vs full</th></tr>{table}</table><img src="figures/loss.png" alt="Actual loss curves for full and sliding attention">
<h2>Window definition and interpretation</h2><p>At query i, W includes the current position: only keys j satisfying max(0,i-W+1) ≤ j ≤ i are visible directly. All later keys and keys at distance W or more are masked. Across multiple layers information can propagate beyond a single layer's window; W=32 is not a global 32-token receptive-field cap.</p><p>For context length 128, W=128 allows every causal key at every position, exactly like full attention. Their logged losses differ by at most {max_loss_difference:.10g}; final checkpoint tensors {'are bitwise equal' if identical_weights else 'are not bitwise equal'} on this CPU run. W=128 can differ from full attention at sequence lengths above 128, which this experiment did not test. All four have the same initial parameters and sampling sequence.</p>
<h2>Limits</h2><p>Every implementation still builds the dense T×T attention matrix and applies a mask; no efficient sliding kernel, memory reduction, or speedup is established. Sequential elapsed times include evaluation and are not controlled throughput benchmarks. Each train-eval and validation value averages {protocol['eval_batches']} fixed minibatches; windows may overlap and do not cover the entire corpus. One seed is descriptive, not statistical significance. Only final checkpoints are saved; recorded best loss need not have a corresponding checkpoint.</p>
<h2>Evidence</h2><p>See protocol.json, environment.json, source snapshots, commands.txt, per-condition manifests, CSV logs, local checkpoints, samples, summary.csv and verification.json. Final validation losses were recomputed and matched; configurations, sampler states, initial weights and full-vs-128 equality were checked.</p><h2>Fixed-prompt samples</h2><p>Same three prompts, seed 2026, maximum 100 new tokens, immediate EOS stop; examples are illustrative.</p>{samples}'''
    (suite/'report.html').write_text(report)
    print(json.dumps(summaries,indent=2),flush=True)
    return summaries

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path)
    summarize(p.parse_args().suite)
