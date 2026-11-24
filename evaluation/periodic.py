"""CPU-only periodic validation evaluator for published pretraining checkpoints.

Reads an atomically published training checkpoint through a pinned file
descriptor, clones its model weights into RAM, then closes the mapping
immediately so no optimizer or checkpoint copies accumulate on disk.
"""
import argparse
import copy
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from evaluation.final import write
from utils.io import sha256_file as sha


def read_snapshot(source):
    """Keep the published inode open while loading a training checkpoint."""
    import torch

    with source.open('rb') as stream:
        before = os.fstat(stream.fileno())
        fd_path = Path(f'/proc/self/fd/{stream.fileno()}')
        if fd_path.exists():
            saved = torch.load(fd_path, map_location='cpu', weights_only=True, mmap=True)
        else:
            saved = torch.load(stream, map_location='cpu', weights_only=True)
            stream.seek(0)
        digest = hashlib.sha256()
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
        model = type(saved['model'])(
            (key, value.detach().clone()) for key, value in saved['model'].items()
        )
        if hasattr(saved['model'], '_metadata'):
            model._metadata = copy.deepcopy(saved['model']._metadata)
        for key, value in model.items():
            original = saved['model'][key]
            if value.dtype != original.dtype or value.shape != original.shape or not torch.equal(value, original):
                raise ValueError('RAM snapshot verification failed: ' + key)
        after = os.fstat(stream.fileno())
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Checkpoint was changed in place during capture')
        result = {k: copy.deepcopy(saved[k]) for k in ('config', 'identity', 'step', 'tokens')}
        result.update(
            model=model,
            checkpoint_sha256=digest.hexdigest(),
            snapshot_method='pinned_inode_then_verified_RAM_clone',
            retained_checkpoint_bytes=0,
        )
        del saved
    gc.collect()
    return result


def monitor_validation(args):
    """Score published pretraining checkpoints on a fixed validation split."""
    import torch
    from dataset.language_model_loader import TokenStream
    from evaluation.final import evaluate as score_split
    from pretraining.model import PretrainingGPT

    run = args.run_dir
    training = json.loads((run / 'manifest.json').read_text())
    config = training['config']
    target = args.target_tokens or config['target_tokens']
    context = config['context_length']
    data_hash = sha(args.manifest)
    if training['identity']['data_sha256'] != data_hash:
        raise ValueError('Validation manifest differs from the run data identity')
    protocol = dict(
        run_dir=str(run.resolve()),
        data_sha256=data_hash,
        split='validation',
        context_length=context,
        interval_tokens=args.interval_tokens,
        target_tokens=target,
        precision='float32',
        device='cpu',
    )
    protocol_path = args.output / 'config.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Periodic validation protocol differs from the existing output')
    else:
        write(protocol_path, protocol)
    points = args.output / 'points'
    points.mkdir(exist_ok=True)
    previous = [json.loads(p.read_text()) for p in points.glob('step-*.json')]
    latest = max((p['snapshot_tokens'] for p in previous), default=0)
    checkpoint = run / 'checkpoint_latest.pt'
    with TokenStream(args.manifest, 'validation', context, verify=True, sequential=True) as stream:
        while latest < target:
            due = min((latest // args.interval_tokens + 1) * args.interval_tokens, target)
            status_path = run / 'status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'running'}
            if checkpoint.exists() and status.get('tokens', 0) >= due:
                snapshot = read_snapshot(checkpoint)
                if snapshot['tokens'] >= due:
                    if snapshot['config'] != config or snapshot['identity'] != training['identity']:
                        raise ValueError('Checkpoint does not match the selected training run')
                    with torch.device('meta'):
                        model = PretrainingGPT(
                            config['model'],
                            backend='sdpa',
                            moe_backend=config.get('moe_backend', 'reference'),
                        )
                    model.load_state_dict(snapshot.pop('model'), strict=True, assign=True)
                    result = dict(
                        score_split(model.eval(), stream, context),
                        **protocol,
                        snapshot_step=snapshot['step'],
                        snapshot_tokens=snapshot['tokens'],
                        checkpoint_sha256=snapshot['checkpoint_sha256'],
                    )
                    write(points / f"step-{snapshot['step']:08d}.json", result)
                    print(json.dumps(result), flush=True)
                    latest = snapshot['tokens']
                    del model
                del snapshot
            if args.once or status['status'] != 'running' or latest >= target:
                return
            time.sleep(getattr(args, 'poll_seconds', 60))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Evaluation results directory (default: RUN_DIR/eval)')
    parser.add_argument('--interval-tokens', type=int, default=500_000_000)
    parser.add_argument('--target-tokens', type=int)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--poll-seconds', type=float, default=60.0)
    parser.add_argument('--once', action='store_true', help='Check once and exit')
    args = parser.parse_args()
    if (
        args.interval_tokens <= 0
        or (args.target_tokens is not None and args.target_tokens <= 0)
        or args.threads < 1
        or args.poll_seconds <= 0
    ):
        parser.error('Positive token budgets, threads, and poll-seconds required')
    if args.output is None:
        args.output = args.run_dir / 'eval'
    if args.run_dir.resolve() == args.output.resolve():
        parser.error('Use an eval subdirectory or a separate output directory')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            monitor_validation(args)
        except Exception as error:
            write(args.output / 'status.json', dict(status='failed', error=repr(error), training_untouched=True))
            raise


if __name__ == '__main__':
    main()
