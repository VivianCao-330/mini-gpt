"""Four short functional ablations, not equal-compute comparisons.
Each condition runs in a fresh CPU process. No model.py edits are required.
"""
import argparse
import csv
import hashlib
import json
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
CONDITIONS = {
    'dense_relu': dict(use_moe=False, activation='relu'),
    'dense_swiglu': dict(use_moe=False, activation='swiglu'),
    'moe_relu': dict(use_moe=True, activation='relu'),
    'moe_swiglu': dict(use_moe=True, activation='swiglu'),
}


class RoutingRecorder:
    """Detached, token-weighted counters; evaluation never updates them."""
    def __init__(self, model):
        self.values = {}
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, MoEFeedForward):
                self.handles.append(module.router.register_forward_hook(
                    self._hook(name, module.top_k)))

    def _hook(self, name, top_k):
        @torch.no_grad()
        def capture(module, inputs, logits):
            if not module.training:
                return
            z = logits.detach().float()
            ids = z.topk(top_k, dim=-1).indices
            counts = torch.bincount(ids.flatten(), minlength=z.shape[-1])
            probs = z.softmax(-1).sum(0)
            if name not in self.values:
                self.values[name] = dict(tokens=0, counts=torch.zeros_like(counts),
                                         probability_sum=torch.zeros_like(probs))
            row = self.values[name]
            row['tokens'] += z.shape[0]
            row['counts'] += counts
            row['probability_sum'] += probs
        return capture

    def snapshot(self, reset=False):
        result = {}
        for name, row in self.values.items():
            counts = row['counts']
            result[name] = dict(
                tokens=row['tokens'], expert_counts=counts.tolist(),
                expert_load=(counts.float() / counts.sum()).tolist(),
                expert_importance=(row['probability_sum'] / row['tokens']).tolist(),
                unused_experts=int((counts == 0).sum()),
            )
        if reset:
            self.values.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()


def worker(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    out = args.output / args.worker
    out.mkdir(parents=True, exist_ok=False)
    config = dict(vocab_size=513, d_model=64, n_heads=4, d_ff=256,
                  n_layers=2, use_rope=True, ffn_bias=False,
                  mtp_block_num=0, use_checkpoint=False,
                  num_selectable_experts=4, num_shared_experts=1,
                  top_k=2, moe_aux_weight=0.01,
                  batch_size=4, context_length=64,
                  learning_rate=3e-4, weight_decay=0.01,
                  **CONDITIONS[args.worker])
    model_keys = set(config) - {'batch_size', 'context_length', 'learning_rate', 'weight_decay'}
    model = GPT(**{key: config[key] for key in model_keys})
    initialize(model, args.seed)
    initial_sha = fingerprint_parameters(model, common_only=True)
    data = [torch.load(ROOT/'data'/f'{split}_tokens.pt', weights_only=True)
            for split in ('train', 'validation')]
    for ids in data:
        if ids.ndim != 1 or ids.dtype != torch.long or len(ids) <= config['context_length']:
            raise ValueError('Invalid token corpus')
        if ids.min() < 0 or ids.max() >= config['vocab_size']:
            raise ValueError('Vocabulary mismatch')
    val_rng = torch.Generator().manual_seed(args.seed + 2)
    val_batches = [batch(data[1], config, val_rng, 'cpu') for _ in range(16)]
    def validate():
        model.eval()
        with torch.no_grad():
            return sum(loss(model, x, y).item() for x, y in val_batches) / len(val_batches)
    initial_val = validate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    rng = torch.Generator().manual_seed(args.seed + 1)
    recorder = RoutingRecorder(model)
    cumulative_counts = {}
    train_seconds = 0.0
    start = time.perf_counter()
    manifest = dict(condition=args.worker, config=config, seed=args.seed,
                    steps=args.steps, device='cpu', torch=str(torch.__version__),
                    python=platform.python_version(), parameters=sum(p.numel() for p in model.parameters()),
                    common_initial_sha256=initial_sha, initial_val_loss=initial_val,
                    data_sha256={n:digest(ROOT/'data'/f'{n}_tokens.pt') for n in ('train','validation')},
                    source_sha256={n:digest(ROOT/n) for n in ('model.py','moe_ablation.py','experiments.py','activation_experiments.py')},
                    status='running', note='One seed; short CPU functional test; unequal parameter and compute budgets.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    with (out/'loss.csv').open('x', newline='') as f, (out/'routing.jsonl').open('x') as routes:
        writer = csv.DictWriter(f, fieldnames=['step','train_main_loss','moe_aux_loss','train_total_loss','val_main_loss','gradient_norm','train_seconds','elapsed_seconds'])
        writer.writeheader()
        for step in range(1, args.steps+1):
            model.train()
            x, y = batch(data[0], config, rng, 'cpu')
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            value, parts = loss(model, x, y, return_parts=True)
            if not torch.isfinite(value):
                raise RuntimeError('Non-finite training loss')
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            train_seconds += time.perf_counter()-tick
            if step == 1 or step % 50 == 0 or step == args.steps:
                stats = recorder.snapshot(reset=True)
                for name, row in stats.items():
                    counts = cumulative_counts.setdefault(name, [0]*len(row['expert_counts']))
                    for i, count in enumerate(row['expert_counts']):
                        counts[i] += count
                routes.write(json.dumps(dict(step=step, layers=stats))+'\n'); routes.flush()
                val = validate()
                row = dict(step=step, train_main_loss=parts['main_loss'].item(),
                           moe_aux_loss=parts['moe_aux_loss'].item(), train_total_loss=value.item(),
                           val_main_loss=val, gradient_norm=norm.item(),
                           train_seconds=train_seconds, elapsed_seconds=time.perf_counter()-start)
                writer.writerow(row); f.flush(); rows.append(row)
                print(args.worker, step, 'val', round(val,4), 'aux',round(parts['moe_aux_loss'].item(),4), flush=True)
    recorder.close()
    torch.save(dict(model=model.state_dict(), config=config, step=args.steps), out/'checkpoint.pt')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss / (1024**2 if sys.platform == 'darwin' else 1024)
    manifest.update(status='completed', final_val_loss=rows[-1]['val_main_loss'],
                    best_val_loss=min([initial_val]+[r['val_main_loss'] for r in rows]),
                    train_seconds=train_seconds, train_tokens_per_second=args.steps*config['batch_size']*config['context_length']/train_seconds,
                    peak_process_rss_mib=rss_mib, cumulative_expert_counts=cumulative_counts,
                    checkpoint_sha256=digest(out/'checkpoint.pt'))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--worker', choices=list(CONDITIONS))
    args=p.parse_args()
    if min(args.steps,args.threads) < 1:
        p.error('steps and threads must be positive')
    if args.worker:
        worker(args); return
    args.output.mkdir(parents=True, exist_ok=False)
    source=args.output/'source'; source.mkdir()
    for name in ('model.py','moe_ablation.py','experiments.py','activation_experiments.py'):
        shutil.copy2(ROOT/name, source/name)
    summaries=[]
    for condition in CONDITIONS:
        command=[sys.executable, str(Path(__file__).resolve()), '--output', str(args.output.resolve()),
                 '--steps',str(args.steps),'--seed',str(args.seed),'--threads',str(args.threads),'--worker',condition]
        with (args.output/f'{condition}.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
        row=json.loads((args.output/condition/'manifest.json').read_text())
        summaries.append(row)
        print(condition, 'completed', row['final_val_loss'],flush=True)
    if len({r['common_initial_sha256'] for r in summaries}) != 1:
        raise RuntimeError('Common initial weights differ')
    (args.output/'summary.json').write_text(json.dumps(summaries,indent=2))
    print('All four conditions completed; common initial weights match.',flush=True)


if __name__ == '__main__':
    main()
