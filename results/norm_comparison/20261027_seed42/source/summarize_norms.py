"""Verify the four normalization conditions and render actual CSV losses."""
import argparse,csv,html,json,math
from pathlib import Path
import torch
from model import GPT
from experiments import batch,digest,loss

FIELDS=('vocab_size','d_model','n_heads','d_ff','n_layers','use_rope','activation','ffn_bias','tied_embedding','qk_norm','use_ffn_norm')

def summarize(suite):
    suite=Path(suite);root=Path(__file__).resolve().parent
    protocol=json.loads((suite/'protocol.json').read_text());torch.set_num_threads(protocol['threads'])
    for name,sha in protocol['source_sha256'].items():
        assert digest(suite/'source'/name)==sha,name
    assert digest(root/'model.py')==protocol['source_sha256']['model.py'],'Restore the archived model source for verification.'
    ids=torch.load(root/'data/validation_tokens.pt',map_location='cpu',weights_only=True)
    assert digest(root/'data/validation_tokens.pt')==protocol['data_sha256']['validation_tokens.pt']
    summaries=[];logs={};manifests=[];states=[];configs=[]
    for name in ('both','qk_only','ffn_only','neither'):
        folder=suite/f'{name}_seed{protocol["seed"]}'
        manifest=json.loads((folder/'manifest.json').read_text());manifests.append(manifest)
        assert manifest['status']=='completed'
        assert manifest['data_sha256']==protocol['data_sha256']
        assert manifest['source_sha256']==protocol['source_sha256']
        assert digest(folder/'checkpoint.pt')==manifest['checkpoint_sha256']
        checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True)
        config=checkpoint['config'];configs.append({k:v for k,v in config.items() if k not in ('qk_norm','use_ffn_norm')})
        assert config==manifest['config'] and checkpoint['step']==protocol['steps']
        states.append(checkpoint['train_rng_state'].clone())
        model=GPT(**{k:config[k] for k in FIELDS});model.load_state_dict(checkpoint['model'],strict=True);model.eval()
        assert model.embedding.weight is not model.lm_head.weight
        expected_parameters=14_571_648 + (1024 if config['qk_norm'] else 0) - (0 if config['use_ffn_norm'] else 3072)
        assert sum(p.numel() for p in model.parameters())==manifest['parameters']==expected_parameters
        for block in model.blocks:
            assert block.attention.qk_norm==config['qk_norm']
            assert block.use_ffn_norm==config['use_ffn_norm']
            assert hasattr(block,'norm2')==config['use_ffn_norm']
        with (folder/'loss.csv').open() as f: rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        expected=sorted({1,protocol['steps'],*range(protocol['eval_interval'],protocol['steps']+1,protocol['eval_interval'])})
        assert [int(r['step']) for r in rows]==expected
        assert all(math.isfinite(v) for r in rows for v in r.values())
        rng=torch.Generator().manual_seed(manifest['validation_seed'])
        with torch.no_grad():
            verified=sum(loss(model,*batch(ids,config,rng,'cpu')).item() for _ in range(config['eval_batches']))/config['eval_batches']
        assert abs(verified-rows[-1]['val_loss'])<1e-7
        last=rows[-1];best=min(rows,key=lambda r:r['val_loss']);logs[name]=rows
        summaries.append(dict(condition=name,qk_norm=config['qk_norm'],use_ffn_norm=config['use_ffn_norm'],steps=int(last['step']),parameters=manifest['parameters'],
                              final_train_minibatch=last['train_loss'],final_train_eval=last['train_eval_loss'],
                              final_val=last['val_loss'],best_recorded_val=best['val_loss'],best_step=int(best['step']),
                              val_perplexity=math.exp(last['val_loss']),elapsed_seconds=last['elapsed_seconds'],
                              checkpoint_verified=True))
        del checkpoint,model
    assert all(c==configs[0] for c in configs)
    assert all(torch.equal(state,states[0]) for state in states)
    assert len({m['common_initial_sha256'] for m in manifests})==1
    baseline=next(r['final_val'] for r in summaries if r['condition']=='ffn_only')
    for r in summaries:r['delta_val_vs_baseline']=r['final_val']-baseline
    with (suite/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]),lineterminator='\n');w.writeheader();w.writerows(summaries)
    (suite/'verification.json').write_text(json.dumps(dict(checkpoints='hashes, strict loads, final validation losses verified',
        normalization_switches='verified after checkpoint reload',identical_common_initial_parameters=True,
        matching_configs_except_norm_switches=True,matching_final_training_sampler_states=True,runs=summaries),indent=2))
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
    fig.suptitle(f'Q/K and pre-FFN RMSNorm · ReLU baseline · seed {protocol["seed"]}')
    fig.savefig(figures/'loss.png',dpi=180);fig.savefig(figures/'loss.svg');plt.close(fig)
    table=''.join(f'<tr><td>{r["condition"]}</td><td>{r["qk_norm"]}</td><td>{r["use_ffn_norm"]}</td><td>{r["parameters"]:,}</td><td>{r["final_train_eval"]:.5f}</td><td>{r["final_val"]:.5f}</td><td>{r["delta_val_vs_baseline"]:+.5f}</td></tr>' for r in summaries)
    values={r['condition']:r['final_val'] for r in summaries}
    effects=dict(qk_effect_with_ffn_norm=values['both']-values['ffn_only'],
                 qk_effect_without_ffn_norm=values['qk_only']-values['neither'],
                 ffn_norm_effect_with_qk=values['both']-values['qk_only'],
                 ffn_norm_effect_without_qk=values['ffn_only']-values['neither'])
    effects['interaction']=effects['qk_effect_with_ffn_norm']-effects['qk_effect_without_ffn_norm']
    (suite/'factorial_effects.json').write_text(json.dumps(effects,indent=2))
    samples=''
    for name in ('both','qk_only','ffn_only','neither'):
        samples+=f'<h3>{name}</h3>'
        for r in json.loads((suite/f'{name}_seed{protocol["seed"]}'/'samples.json').read_text()):
            samples+=f'<p><b>{html.escape(r["prompt"])}</b></p><pre>{html.escape(r["text"])}</pre>'
    report=f'''<!doctype html><meta charset="utf-8"><title>Normalization comparison</title>
<style>body{{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui}}td,th{{border:1px solid #ddd;padding:8px}}table{{border-collapse:collapse}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f5f5f5;padding:14px}}</style>
<h1>mini-gpt: Q/K and pre-FFN RMSNorm</h1><p>Four actual fresh CPU runs: {protocol['steps']} updates each, seed {protocol['seed']}. ReLU, FFN width 1536 with biases, untied embeddings, RoPE on, batch 4, context 128, AdamW learning rate 0.0003 and decay 0.01.</p>
<table><tr><th>Condition</th><th>Q/K norm</th><th>FFN norm</th><th>Parameters</th><th>Train eval</th><th>Validation</th><th>Delta vs baseline</th></tr>{table}</table><img src="figures/loss.png" alt="Actual loss curves for all four normalization settings">
<h2>What is being toggled?</h2><p>Q and K are RMS-normalized over the 64-dimensional head axis before RoPE; V is unchanged. Q/K gamma vectors are shared across heads in each layer. The sqrt(head_dim) score scaling is retained. FFN norm means RMSNorm applied before the FFN, after the attention residual. This is pre-normalization of the FFN, not post-residual normalization. norm1 before attention and final_norm remain active in every condition. Neither therefore does not mean all normalization is removed.</p>
<h2>Controls and interpretation</h2><p>All parameters present in every model start identically using stable per-module seeds. Added RMSNorm scales start at one. Both sampler seeds and all training settings are held constant; train-eval and validation average {protocol['eval_batches']} fixed batches each after an update. The baseline is ffn_only: the original model with Q/K norm off and FFN norm on. Enabling Q/K norm adds 1024 parameters; disabling FFN norm removes 3072 parameters across eight layers. These differences are recorded rather than compensated.</p>
<p>These single-seed, sampled-window results are descriptive, not statistical significance or full-validation results. Timings are sequential elapsed time including evaluation and are not controlled throughput measurements. Recorded minima refer to CSV evaluations; only final checkpoints are saved. Previous runs remain separate.</p>
<h2>Factorial contrasts</h2><p>Negative loss differences favor enabling the named normalization. The interaction is the change in the Q/K effect when FFN normalization is enabled. These are numerical contrasts from one seed, not significance tests.</p><pre>{html.escape(json.dumps(effects,indent=2))}</pre>
<h2>Evidence</h2><p>See protocol.json, environment.json, source snapshots, commands.txt, per-condition manifests, CSV logs, local checkpoints and samples, summary.csv, verification.json, and factorial_effects.json. Final validation losses were recomputed from checkpoints and matched their CSVs; configuration and sampling states were checked.</p><h2>Fixed-prompt samples</h2><p>Same three prompts, seed 2026, maximum 100 new tokens, immediate EOS stop; examples are illustrative.</p>{samples}'''
    (suite/'report.html').write_text(report)
    print(json.dumps(summaries,indent=2),flush=True)
    return summaries

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path)
    summarize(p.parse_args().suite)
