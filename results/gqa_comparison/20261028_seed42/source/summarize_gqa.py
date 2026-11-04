"""Verify saved GQA checkpoints and summarize matched training runs."""
import argparse,csv,html,json,math
from pathlib import Path
import torch
from model import GPT
from experiments import batch,digest,loss

CONDITIONS=('mha_kv6_ff1536','gqa_kv3_ff1536','gqa_kv2_ff1536','mqa_kv1_ff1536','gqa_kv2_ff1792')
FIELDS=('vocab_size','d_model','n_heads','d_ff','n_layers','use_rope','activation','ffn_bias','tied_embedding','qk_norm','use_ffn_norm','sliding_window','n_kv_heads')

def summarize(suite):
    suite=Path(suite);root=Path(__file__).resolve().parent
    protocol=json.loads((suite/'protocol.json').read_text());torch.set_num_threads(protocol['threads'])
    for name,sha in protocol['source_sha256'].items():assert digest(suite/'source'/name)==sha,name
    assert digest(root/'model.py')==protocol['source_sha256']['model.py'],'Restore archived model source for verification.'
    ids=torch.load(root/'data/validation_tokens.pt',map_location='cpu',weights_only=True)
    assert digest(root/'data/validation_tokens.pt')==protocol['data_sha256']['validation_tokens.pt']
    summaries=[];logs={};manifests=[];states=[];configs=[]
    for name in CONDITIONS:
        folder=suite/f'{name}_seed{protocol["seed"]}'
        manifest=json.loads((folder/'manifest.json').read_text());manifests.append(manifest)
        assert manifest['status']=='completed'
        assert manifest['data_sha256']==protocol['data_sha256']
        assert manifest['source_sha256']==protocol['source_sha256']
        assert digest(folder/'checkpoint.pt')==manifest['checkpoint_sha256']
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        config=checkpoint['config'];configs.append({k:v for k,v in config.items() if k not in ('n_kv_heads','d_ff')})
        assert config==manifest['config'] and checkpoint['step']==protocol['steps']
        states.append(checkpoint['train_rng_state'].clone())
        model=GPT(**{k:config[k] for k in FIELDS});model.load_state_dict(checkpoint['model'],strict=True);model.eval()
        assert model.embedding.weight is not model.lm_head.weight
        kv=config['n_kv_heads'];dff=config['d_ff']
        expected=14_571_648-8*2*384*(384-kv*64)+8*(dff-1536)*(2*384+1)
        assert sum(p.numel() for p in model.parameters())==manifest['parameters']==expected
        for block in model.blocks:
            assert block.attention.n_heads==6 and block.attention.n_kv_heads==kv
            assert block.attention.sliding_window is None and block.attention.qk_norm is False
        with (folder/'loss.csv').open() as f:rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        steps=sorted({1,protocol['steps'],*range(protocol['eval_interval'],protocol['steps']+1,protocol['eval_interval'])})
        assert [int(r['step']) for r in rows]==steps and all(math.isfinite(v) for r in rows for v in r.values())
        rng=torch.Generator().manual_seed(manifest['validation_seed'])
        with torch.no_grad():
            verified=sum(loss(model,*batch(ids,config,rng,'cpu')).item() for _ in range(config['eval_batches']))/config['eval_batches']
        assert abs(verified-rows[-1]['val_loss'])<1e-7
        last=rows[-1];best=min(rows,key=lambda r:r['val_loss']);logs[name]=rows
        summaries.append(dict(condition=name,query_heads=6,kv_heads=kv,ffn_width=dff,
            steps=int(last['step']),parameters=manifest['parameters'],
            final_train_minibatch=last['train_loss'],final_train_eval=last['train_eval_loss'],
            final_val=last['val_loss'],best_recorded_val=best['val_loss'],best_step=int(best['step']),
            val_perplexity=math.exp(last['val_loss']),elapsed_seconds=last['elapsed_seconds'],checkpoint_verified=True))
        del checkpoint,model
    assert all(c==configs[0] for c in configs)
    assert all(torch.equal(state,states[0]) for state in states)
    assert len({m['common_initial_sha256'] for m in manifests})==1
    assert len({m['ffn_initial_sha256'] for m in manifests[:4]})==1
    base=summaries[0]['final_val']
    for r in summaries:r['delta_val_vs_mha']=r['final_val']-base
    with (suite/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]),lineterminator='\n');w.writeheader();w.writerows(summaries)
    (suite/'verification.json').write_text(json.dumps(dict(checkpoints='hashes, strict loads, final validation losses verified',
        architecture='KV-head configuration and parameter counts verified after loading',
        shared_parameters_identically_initialized=True,same_width_ffn_initialization_identical=True,
        configurations_match_except_kv_heads_and_ffn_width=True,training_sampler_states_match=True,runs=summaries),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=suite/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for name,rows in logs.items():
        for ax,key in zip(axes,('train_eval_loss','val_loss')):
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',ms=3,label=name)
    for ax,title in zip(axes,('Fixed training windows','Fixed validation windows')):
        ax.set(xlabel='Optimizer step',ylabel='Cross entropy (nats/token)',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle(f'GQA: six query heads · seed {protocol["seed"]}')
    fig.savefig(figures/'loss.png',dpi=180);fig.savefig(figures/'loss.svg');plt.close(fig)
    table=''.join(f'<tr><td>{r["condition"]}</td><td>{r["kv_heads"]}</td><td>{r["ffn_width"]}</td><td>{r["parameters"]:,}</td><td>{r["final_train_eval"]:.5f}</td><td>{r["final_val"]:.5f}</td><td>{r["delta_val_vs_mha"]:+.5f}</td></tr>' for r in summaries)
    samples=''
    for name in CONDITIONS:
        samples+=f'<h3>{name}</h3>'
        for r in json.loads((suite/f'{name}_seed{protocol["seed"]}'/'samples.json').read_text()):
            samples+=f'<p><b>{html.escape(r["prompt"])}</b></p><pre>{html.escape(r["text"])}</pre>'
    report=f'''<!doctype html><meta charset="utf-8"><title>Grouped-query attention comparison</title>
<style>body{{max-width:1120px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui}}td,th{{border:1px solid #ddd;padding:8px}}table{{border-collapse:collapse}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:14px}}</style>
<h1>mini-gpt: grouped-query attention</h1><p>Five actual fresh CPU runs: {protocol['steps']} updates each, seed {protocol['seed']}. Every run uses six query heads, model width 384, eight layers, ReLU, FFN biases, untied embeddings, RoPE, full causal attention, batch 4, context 128, AdamW lr 0.0003 and decay 0.01.</p>
<table><tr><th>Condition</th><th>KV heads</th><th>FFN width</th><th>Parameters</th><th>Train eval</th><th>Validation</th><th>Δ vs MHA</th></tr>{table}</table><img src="figures/loss.png" alt="Actual GQA comparison loss curves">
<h2>Two comparisons</h2><p>Fixed architecture: compare MHA (6 KV heads) with GQA (2 KV heads), both FFN width 1536. Query-head count, hidden width, training data and optimizer settings are fixed, while K/V capacity and total parameter count decrease. Three and one KV heads give additional grouping levels; one KV head is multi-query attention.</p><p>Approximately parameter-matched: compare MHA 6 KV/FFN 1536 with GQA 2 KV/FFN 1792. The latter has 2,048 more parameters overall (0.014%). The FFN is wider, so this comparison changes both grouping and FFN capacity and cannot isolate GQA alone. No claim of exact parameter equality is made.</p>
<h2>Controls and limitations</h2><p>Common embedding, Q/O projections, norms and output-head weights are initialized identically across all conditions. FFN initialization is identical for the four 1536-width runs. K/V tensor shapes vary; the wider FFN has differently shaped tensors. The same training-window sequence and fixed evaluation windows are used. Train-eval and validation each average {protocol['eval_batches']} batches after an update, not full-dataset loss. One paired seed does not establish statistical significance. Timings include evaluation and are not controlled throughput measurements.</p><p>The implementation materializes repeated K/V tensors and a dense attention matrix. No KV cache is implemented or benchmarked; this experiment does not demonstrate inference speed or actual cache-memory savings. Fewer unique K/V channels imply a smaller hypothetical KV cache if a suitably compact cache is implemented, but that is not measured here. Only final checkpoints are saved; a recorded minimum can be an earlier step.</p>
<h2>Evidence</h2><p>protocol.json, environment.json, source snapshots, commands.txt, per-run manifests, CSV logs, local checkpoints and samples, summary.csv and verification.json. Final validation loss was recomputed from each checkpoint; parameter counts, architecture, configuration and sampler states were verified.</p><h2>Fixed-prompt samples</h2><p>Same three prompts, seed 2026, maximum 100 new tokens; samples are illustrative.</p>{samples}'''
    (suite/'report.html').write_text(report)
    print(json.dumps(summaries,indent=2),flush=True)
    return summaries
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path)
    summarize(p.parse_args().suite)
