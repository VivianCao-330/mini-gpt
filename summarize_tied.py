"""Verify tied/untied checkpoints and render recorded loss curves."""
import argparse,csv,html,json,math
from pathlib import Path
import torch
from model import GPT
from experiments import batch,digest,loss

FIELDS=('vocab_size','d_model','n_heads','d_ff','n_layers','use_rope','activation','ffn_bias','tied_embedding')

def summarize(suite):
    suite=Path(suite);root=Path(__file__).resolve().parent
    protocol=json.loads((suite/'protocol.json').read_text());torch.set_num_threads(protocol['threads'])
    for name,sha in protocol['source_sha256'].items():
        assert digest(suite/'source'/name)==sha,name
    assert digest(root/'model.py')==protocol['source_sha256']['model.py'],'Restore the archived model source for verification.'
    ids=torch.load(root/'data/validation_tokens.pt',map_location='cpu',weights_only=True)
    assert digest(root/'data/validation_tokens.pt')==protocol['data_sha256']['validation_tokens.pt']
    summaries=[];logs={};manifests=[];states=[];configs=[]
    for name in ('untied','tied'):
        folder=suite/f'{name}_seed{protocol["seed"]}'
        manifest=json.loads((folder/'manifest.json').read_text());manifests.append(manifest)
        assert manifest['status']=='completed'
        assert manifest['data_sha256']==protocol['data_sha256']
        assert manifest['source_sha256']==protocol['source_sha256']
        assert digest(folder/'checkpoint.pt')==manifest['checkpoint_sha256']
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        config=checkpoint['config'];configs.append({k:v for k,v in config.items() if k!='tied_embedding'})
        assert config==manifest['config'] and checkpoint['step']==protocol['steps']
        states.append(checkpoint['train_rng_state'].clone())
        model=GPT(**{k:config[k] for k in FIELDS});model.load_state_dict(checkpoint['model'],strict=True);model.eval()
        assert (model.embedding.weight is model.lm_head.weight)==config['tied_embedding']
        if config['tied_embedding']:
            assert torch.equal(checkpoint['model']['embedding.weight'],checkpoint['model']['lm_head.weight'])
        assert sum(p.numel() for p in model.parameters())==manifest['parameters']
        with (folder/'loss.csv').open() as f: rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        expected=sorted({1,protocol['steps'],*range(protocol['eval_interval'],protocol['steps']+1,protocol['eval_interval'])})
        assert [int(r['step']) for r in rows]==expected
        assert all(math.isfinite(v) for r in rows for v in r.values())
        rng=torch.Generator().manual_seed(manifest['validation_seed'])
        with torch.no_grad():
            verified=sum(loss(model,*batch(ids,config,rng,'cpu')).item() for _ in range(config['eval_batches']))/config['eval_batches']
        assert abs(verified-rows[-1]['val_loss'])<1e-7
        last=rows[-1];best=min(rows,key=lambda r:r['val_loss']);logs[name]=rows
        summaries.append(dict(condition=name,steps=int(last['step']),parameters=manifest['parameters'],
                              final_train_minibatch=last['train_loss'],final_train_eval=last['train_eval_loss'],
                              final_val=last['val_loss'],best_recorded_val=best['val_loss'],best_step=int(best['step']),
                              val_perplexity=math.exp(last['val_loss']),elapsed_seconds=last['elapsed_seconds'],
                              checkpoint_verified=True))
        del checkpoint,model
    assert configs[0]==configs[1] and torch.equal(states[0],states[1])
    assert manifests[0]['initial_state_sha256']==manifests[1]['initial_state_sha256']
    assert summaries[0]['parameters']-summaries[1]['parameters']==513*384
    for r in summaries:r['delta_val_vs_untied']=r['final_val']-summaries[0]['final_val']
    with (suite/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]),lineterminator='\n');w.writeheader();w.writerows(summaries)
    (suite/'verification.json').write_text(json.dumps(dict(checkpoints='hashes, strict loads, final validation losses verified',
        alias='tied parameter identity verified after reload',identical_initial_numerical_state=True,
        matching_configs_except_tying=True,matching_final_training_sampler_states=True,runs=summaries),indent=2))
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
    fig.suptitle(f'Tied vs untied embeddings · ReLU baseline · seed {protocol["seed"]}')
    fig.savefig(figures/'loss.png',dpi=180);fig.savefig(figures/'loss.svg');plt.close(fig)
    table=''.join(f'<tr><td>{r["condition"]}</td><td>{r["parameters"]:,}</td><td>{r["final_train_eval"]:.5f}</td><td>{r["final_val"]:.5f}</td><td>{r["delta_val_vs_untied"]:+.5f}</td><td>{r["val_perplexity"]:.3f}</td></tr>' for r in summaries)
    samples=''
    for name in ('untied','tied'):
        samples+=f'<h3>{name}</h3>'
        for r in json.loads((suite/f'{name}_seed{protocol["seed"]}'/'samples.json').read_text()):
            samples+=f'<p><b>{html.escape(r["prompt"])}</b></p><pre>{html.escape(r["text"])}</pre>'
    report=f'''<!doctype html><meta charset="utf-8"><title>Tied vs untied embeddings</title>
<style>body{{max-width:1000px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui}}td,th{{border:1px solid #ddd;padding:8px}}table{{border-collapse:collapse}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:14px}}</style>
<h1>mini-gpt: tied vs untied embeddings</h1><p>Actual fresh CPU runs: {protocol['steps']} updates, seed {protocol['seed']}. ReLU, FFN width 1536 with biases, RoPE on, batch 4, context 128, AdamW learning rate 0.0003 and decay 0.01.</p>
<table><tr><th>Condition</th><th>Parameters</th><th>Train eval</th><th>Validation</th><th>Δ vs untied</th><th>Token PPL</th></tr>{table}</table><img src="figures/loss.png" alt="Actual tied and untied loss curves">
<h2>Control and interpretation</h2><p>Both models begin with identical numerical state tensors and logits. The untied head is initialized as a copy of its embedding, then kept independent; the tied model shares that parameter. This controls for differing embedding/head initialization scales and tests the effect of the sharing constraint during optimization. It is not a comparison of arbitrary default initializations. Tying removes 196,992 unique parameters, without compensating elsewhere. Shared gradients combine input-embedding and output-head contributions; AdamW tracks the shared parameter once.</p>
<p>The same training windows and fixed validation windows are used. Train/validation evaluations each average {protocol['eval_batches']} batches after an update; these are sampled windows, not full-corpus averages. Single-seed results do not establish statistical significance. Elapsed times include evaluation and are not controlled speed benchmarks. Previous results used different initialization protocols; this fresh untied run is the comparator.</p>
<h2>Evidence</h2><p>Each run retains loss.csv, manifest.json, local ignored checkpoint.pt, and samples.json. Source snapshots and environment/protocol records preserve reproduction details. Final checkpoint loss was recomputed and matched its CSV; alias identity was checked after loading.</p><h2>Fixed-prompt samples</h2><p>Same prompts, seed 2026, maximum 100 new tokens, immediate EOS stop; examples are illustrative.</p>{samples}'''
    (suite/'report.html').write_text(report)
    print(json.dumps(summaries,indent=2),flush=True)
    return summaries

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path)
    summarize(p.parse_args().suite)
