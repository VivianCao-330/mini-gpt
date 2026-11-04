"""Verify checkpoints and summarize a completed MoE study without retraining."""
import argparse,csv,json,math,statistics
from pathlib import Path
import torch
from model import GPT
from experiments import digest
from moe_study import split_windows,evaluate,CONDITIONS


def summarize(suite):
    suite=Path(suite); summaries=json.loads((suite/'summary.json').read_text())
    torch.set_num_threads(4)
    ids=torch.load(Path(__file__).resolve().parent/'data/validation_tokens.pt',weights_only=True)
    windows=split_windows(ids[:len(ids)//2],count=128)
    runs=[];curves={};checks=[]
    for m in summaries:
        name=m['condition'];seed=m['seed'];folder=suite/f'{name}_seed{seed}'
        assert m['status']=='completed'
        assert digest(folder/'checkpoint.pt')==m['checkpoint_sha256']
        for file,sha in m['source_sha256'].items():
            assert digest(suite/'source'/file)==sha
            assert digest(Path(__file__).resolve().parent/file)==sha,'Use matching saved source to verify model.'
        assert digest(Path(__file__).resolve().parent/'data/validation_tokens.pt')==m['data_sha256']['validation']
        ck=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
        assert ck['step']==m['steps'] and ck['config']==m['config']
        model=GPT(**ck['config']);model.load_state_dict(ck['model'],strict=True)
        observed=evaluate(model,windows,'cpu')
        assert abs(observed-m['final_dev_loss'])<3e-4,(name,seed,observed,m['final_dev_loss'])
        with (folder/'loss.csv').open() as f:rows=list(csv.DictReader(f))
        assert int(rows[-1]['step'])==m['steps']
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        curves[name,seed]=rows
        r=dict(condition=name,seed=seed,parameters=m['parameters'],initial_val=m['initial_dev_loss'],
               final_val=m['final_dev_loss'],report_loss=m['report_loss'],train_seconds=m['train_seconds'],
               tokens_per_second=m['tokens_per_second'],cpu_recomputed_val=observed)
        runs.append(r);checks.append(dict(condition=name,seed=seed,abs_val_delta=abs(observed-m['final_dev_loss'])))
    for seed in set(m['seed'] for m in summaries):
        assert len({m['common_initial_sha256'] for m in summaries if m['seed']==seed})==1
    with (suite/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(runs[0]));w.writeheader();w.writerows(runs)
    groups=[]
    for name in CONDITIONS:
        selected=[r for r in runs if r['condition']==name]
        if not selected:continue
        vals=[r['report_loss'] if r['report_loss'] is not None else r['final_val'] for r in selected]
        groups.append(dict(condition=name,n=len(vals),metric='report' if selected[0]['report_loss'] is not None else 'pilot_dev',
                           mean=statistics.mean(vals),sd=statistics.stdev(vals) if len(vals)>1 else None))
    pairs=[]
    for act in ('relu','swiglu'):
        for baseline in ('moe_aux0','dense_active','dense_total'):
            for seed in sorted({r['seed'] for r in runs}):
                lookup={(r['condition'],r['seed']):r for r in runs}
                a=lookup.get(('moe_aux01_'+act,seed));b=lookup.get((baseline+'_'+act,seed))
                if a and b:
                    av=a['report_loss'] if a['report_loss'] is not None else a['final_val']
                    bv=b['report_loss'] if b['report_loss'] is not None else b['final_val']
                    pairs.append(dict(activation=act,baseline=baseline,seed=seed,moe_minus_baseline=av-bv))
    (suite/'verification.json').write_text(json.dumps(dict(checkpoints=checks,groups=groups,paired_differences=pairs,
       note='CPU checkpoint verification tolerance 0.0003; MPS operations may be nondeterministic. No statistical significance claim.'),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,act in zip(axes,('relu','swiglu')):
        for variant in ('dense_active','dense_total','moe_aux0','moe_aux01'):
            name=variant+'_'+act
            all_curves=[rows for (n,s),rows in curves.items() if n==name]
            if not all_curves:continue
            steps=[int(row['step']) for row in all_curves[0]]
            means=[statistics.mean(float(rows[i]['val_loss']) for rows in all_curves) for i in range(len(steps))]
            ax.plot(steps,means,label=variant)
        ax.set(title=act,xlabel='Optimizer step',ylabel='Development cross entropy (nats/token)');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('MoE study: mean development loss; pilot is not a quality result' if summaries[0]['stage']=='pilot' else 'MoE study: mean development loss across seeds')
    (suite/'figures').mkdir(exist_ok=True);fig.savefig(suite/'figures/loss.png',dpi=180);fig.savefig(suite/'figures/loss.svg');plt.close(fig)
    print(json.dumps(dict(runs=len(runs),verified=True,groups=groups),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);a=p.parse_args();summarize(a.suite)
