"""Single-GPU, token-budgeted pretraining with complete update-boundary resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import random
import signal
import time

import torch
from torch.nn import functional as F

from dataset.language_model_loader import TokenStream
from dataset.token_cache import digest, write_json
from engines.checkpoints import archive_completed, require_resumable, save_checkpoint
from engines.optimizers import HybridOptimizer
from engines.training import optimizer_step
from utils.profiling import region
from .model import PretrainingGPT, archive_factory


def source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for package in ('models', 'tokenization', 'dataset', 'engines', 'kernels', 'pretraining', 'utils'):
        paths += sorted((root / package).glob('*.py'))
    return {str(p.relative_to(root)): digest(p) for p in paths}


def rollback_metrics(path, step):
    """Remove updates published after the last recoverable optimizer step."""
    if not path.exists():
        return
    with path.open('r+b') as log:
        while True:
            offset = log.tell()
            line = log.readline()
            if not line:
                return
            if not line.endswith(b'\n') or json.loads(line)['step'] > step:
                log.truncate(offset)
                return


def lr_factor(tokens, total, warmup, minimum=0.1):
    if tokens <= warmup:
        return tokens / max(1, warmup)
    progress = min(1.0, (tokens - warmup) / max(1, total - warmup))
    return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_seeds(config):
    """Expand the legacy shared seed and record the effective seeds for each run."""
    c = dict(config)
    shared = c.pop('seed', 42)
    c.setdefault('init_seed', shared)
    c.setdefault('data_seed', shared)
    c.setdefault('eval_seed', 123456)
    for key in ('init_seed', 'data_seed', 'eval_seed'):
        if type(c[key]) is not int:
            raise ValueError(f'{key} must be an integer')
    if not -(2 ** 63) <= c['init_seed'] < 2 ** 64:
        raise ValueError('init_seed is outside the PyTorch seed range')
    for key in ('data_seed', 'eval_seed'):
        if c[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    return c


def validate_config(config):
    c = resolve_seeds(config)
    for key in ('target_tokens', 'context_length', 'batch_tokens', 'microbatch', 'eval_sequences'):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be positive integer')
    if 'log_interval' in c and (type(c['log_interval']) is not int or c['log_interval'] <= 0):
        raise ValueError('log_interval must be positive integer')
    if 'min_lr_ratio' in c:
        ratio = c['min_lr_ratio']
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.0 <= ratio <= 1.0:
            raise ValueError('min_lr_ratio must be between 0 and 1')
    if c['batch_tokens'] % c['context_length']:
        raise ValueError('Effective batch must contain whole sequences')
    c['steps'] = math.ceil(c['target_tokens'] / c['batch_tokens'])
    return c


def configure_runtime(config):
    device = torch.device(config.get('device', 'cuda'))
    cuda = device.type == 'cuda'
    if config.get('bf16', True) and (not cuda or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 run requires a supported CUDA device')
    torch.set_num_threads(config.get('cpu_threads', 4))
    torch.manual_seed(config['init_seed'])
    random.seed(config['init_seed'])
    if cuda:
        torch.cuda.manual_seed_all(config['init_seed'])
        torch.backends.cuda.matmul.allow_tf32 = True
    return device, cuda


def build_identity(manifest, data, device):
    identity = dict(
        data_sha256=digest(manifest),
        source_sha256=source_identity(),
        torch=str(torch.__version__),
        device_type=device.type,
    )
    tokenizer_hash = (
        data.manifest['tokenizer'].get('merges_sha256')
        or data.manifest['tokenizer'].get('sha256')
    )
    if tokenizer_hash:
        identity['tokenizer_sha256'] = tokenizer_hash
    return identity


def restore_checkpoint(output, model, optimizer, data, config, identity, cuda):
    staged_best = output / '.development-best.pt'
    best_path = output / 'best.pt'
    saved = torch.load(output / 'checkpoint_latest.pt', map_location='cpu', weights_only=False)
    require_resumable(saved)
    if resolve_seeds(saved['config']) != config or saved['identity'] != identity:
        raise ValueError('Resume config/source/data/runtime differs from checkpoint')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    data.load_state_dict(saved['sampler'])
    torch.set_rng_state(saved['torch_rng'])
    random.setstate(saved['python_rng'])
    if cuda:
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    step, tokens, best = saved['step'], saved['tokens'], saved['best_validation']
    elapsed_before = saved['elapsed_seconds']
    migration_record = saved.get('execution_migration')
    rollback_metrics(output / 'metrics.jsonl', step)
    if staged_best.exists():
        candidate = torch.load(staged_best, map_location='cpu', weights_only=True, mmap=True)
        if candidate['step'] <= step and candidate['best_validation'] == best:
            staged_best.replace(best_path)
        else:
            staged_best.unlink()
        del candidate
    write_json(output / 'status.json', dict(status='running', step=step, tokens=tokens))
    del saved
    return step, tokens, best, elapsed_before, migration_record


@torch.no_grad()
def evaluate_stream(model, validation, eval_sequences, microbatch, device, amp):
    model.eval()
    validation.cursor, validation.epoch = 0, None
    loss_sum, count = 0.0, 0
    for first in range(0, eval_sequences, microbatch):
        x, y = validation.batch(min(microbatch, eval_sequences - first))
        with amp():
            logits = model(x.to(device))
            value = F.cross_entropy(
                logits.float().flatten(0, 1),
                y.to(device).flatten(),
                reduction='sum',
            )
        loss_sum += value.item()
        count += y.numel()
    model.train()
    return loss_sum / count


def prepare_update_batch(data, batch_tokens, context_length, remaining, cuda):
    count = min(batch_tokens, remaining)
    batch_size = math.ceil(count / context_length)
    with region('data_loading', False):
        x, y = data.batch(batch_size)
        if y.numel() > count:
            y.flatten()[count:] = -100
        if cuda:
            x, y = x.pin_memory(), y.pin_memory()
        return x, y, count, data.state_dict()


def run_update_step(training_model, model, optimizer, x_cpu, y_cpu, count, config, device, cuda, amp):
    sums = torch.zeros(2, device=device)

    def losses():
        for first in range(0, len(x_cpu), config['microbatch']):
            with region('H2D', cuda):
                x = x_cpu[first:first + config['microbatch']].to(device, non_blocking=True)
                y = y_cpu[first:first + config['microbatch']].to(device, non_blocking=True)
            valid = min(y.numel(), count - first * config['context_length'])
            with region('forward', cuda), amp():
                logits, aux = training_model(x, return_aux_loss=True)
                ce = F.cross_entropy(
                    logits.float().flatten(0, 1),
                    y.flatten(),
                    reduction='sum',
                    ignore_index=-100,
                )
                loss = ce / count + config['moe_aux_weight'] * aux * valid / count
            yield loss
            sums.add_(torch.stack((ce.detach(), aux.detach() * valid)))

    norm = None

    def finish_update():
        nonlocal norm
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config['clip_norm'],
            error_if_nonfinite=True,
        )
        if not torch.isfinite(sums).all():
            raise RuntimeError('Non-finite loss')

    with region('training_step', cuda):
        optimizer_step(optimizer, losses(), after_backward=finish_update)
    return sums, norm


@contextmanager
def _stop_signal_guard():
    """Capture SIGTERM/SIGINT so the run pauses cleanly at the next update boundary."""
    state = {'requested': False}
    previous = {}

    def handle(_signum, _frame):
        state['requested'] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, handle)
        except ValueError:
            pass
    try:
        yield state
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def build_checkpoint_state(
    model,
    optimizer,
    config,
    identity,
    *,
    step,
    tokens,
    best,
    elapsed_seconds,
    committed_sampler,
    cuda,
    migration_record=None,
    include_optimizer=True,
):
    state = dict(
        model=model.state_dict(),
        config=config,
        identity=identity,
        step=step,
        tokens=tokens,
        best_validation=best,
        elapsed_seconds=elapsed_seconds,
    )
    if migration_record is not None:
        state['execution_migration'] = migration_record
    if include_optimizer:
        state.update(
            optimizer=optimizer.state_dict(),
            sampler=committed_sampler,
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if cuda else [],
        )
    else:
        state.update(resume_supported=False, format='weights_only', role='development_best')
    return state


def run(config, manifest, output, *, resume=False, stop_after_steps=None,
        deadline=None, profile=False):
    c = validate_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    device, cuda = configure_runtime(c)
    min_lr_ratio = c.get('min_lr_ratio', 0.1)

    with (
        TokenStream(manifest, 'train', c['context_length'], c['data_seed']) as data,
        TokenStream(manifest, 'validation', c['context_length'], c['eval_seed']) as validation,
    ):
        if data.manifest['tokenizer']['vocab_size'] != c['model']['vocab_size']:
            raise ValueError('Model/tokenizer vocabulary mismatch')
        identity = build_identity(manifest, data, device)
        model = PretrainingGPT(
            c['model'],
            backend=c['backend'],
            activation_checkpointing=c['activation_checkpointing'],
            moe_backend=c.get('moe_backend', 'reference'),
            compile_ffn=c.get('compile_ffn', False),
        ).to(device)
        optimizer = HybridOptimizer(
            model,
            muon_lr=c['muon_lr'],
            aux_lr=c['aux_lr'],
            router_lr=c['router_lr'],
            router_optimizer=c['router_optimizer'],
            fused=c.get('fused', True),
        )
        step, tokens, best, elapsed_before = 0, 0, float('inf'), 0.0
        migration_record = None
        staged_best = output / '.development-best.pt'
        best_path = output / 'best.pt'
        if resume:
            step, tokens, best, elapsed_before, migration_record = restore_checkpoint(
                output, model, optimizer, data, c, identity, cuda,
            )

        training_model = torch.compile(model) if c.get('compile', False) else model

        def amp():
            return torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=c.get('bf16', True),
            )
        start = time.monotonic()
        manifest_record = dict(
            status='running',
            config=c,
            identity=identity,
            parameters=sum(p.numel() for p in model.parameters()),
            communication='not applicable: one GPU, no distributed collectives',
            initialized_from='scratch',
            packed_documents=True,
        )
        if migration_record is not None:
            manifest_record['execution_migration'] = migration_record
        write_json(output / 'manifest.json', manifest_record)
        committed_sampler = data.state_dict()
        log_interval = c.get('log_interval', 1)

        def save_latest(current_model, current_optimizer):
            state = build_checkpoint_state(
                current_model,
                current_optimizer,
                c,
                identity,
                step=step,
                tokens=tokens,
                best=best,
                elapsed_seconds=elapsed_before + time.monotonic() - start,
                committed_sampler=committed_sampler,
                cuda=cuda,
                migration_record=migration_record,
                include_optimizer=True,
            )
            save_checkpoint(output / 'checkpoint_latest.pt', state)
            if staged_best.exists():
                staged_best.replace(best_path)

        profiler = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
                + ([torch.profiler.ProfilerActivity.CUDA] if cuda else []),
                record_shapes=True,
                profile_memory=True,
            )
            if profile
            else nullcontext()
        )
        row = {}
        # The future may advance the reader. Checkpoints store only the consumed
        # update's cursor, so unconsumed prefetched batches replay exactly on resume.
        with ThreadPoolExecutor(max_workers=1) as pool, profiler as prof, _stop_signal_guard() as stop_signal:
            future = (
                pool.submit(
                    prepare_update_batch,
                    data,
                    c['batch_tokens'],
                    c['context_length'],
                    c['target_tokens'] - tokens,
                    cuda,
                )
                if tokens < c['target_tokens']
                else None
            )
            with (output / 'metrics.jsonl').open('a') as log:
                while tokens < c['target_tokens']:
                    if stop_signal['requested'] or (output / 'STOP_REQUESTED').exists():
                        break
                    if deadline is not None and time.time() >= deadline:
                        break
                    update_start = time.monotonic()
                    x_cpu, y_cpu, count, next_sampler = future.result()
                    remaining = c['target_tokens'] - tokens - count
                    if remaining:
                        future = pool.submit(
                            prepare_update_batch,
                            data,
                            c['batch_tokens'],
                            c['context_length'],
                            remaining,
                            cuda,
                        )
                    factor = lr_factor(
                        tokens + count, c['target_tokens'], c['warmup_tokens'], minimum=min_lr_ratio,
                    )
                    for group in optimizer.param_groups:
                        group['lr'] = group['peak_lr'] * factor

                    sums, norm = run_update_step(
                        training_model, model, optimizer, x_cpu, y_cpu, count, c, device, cuda, amp,
                    )
                    if cuda:
                        torch.cuda.synchronize()
                    tokens += count
                    step += 1
                    committed_sampler = next_sampler
                    seconds = time.monotonic() - update_start
                    row = dict(
                        step=step,
                        tokens=tokens,
                        train_ce=(sums[0] / count).item(),
                        router_aux=(sums[1] / count).item(),
                        grad_norm=norm.item(),
                        update_seconds=seconds,
                        tokens_per_second=count / seconds,
                        elapsed_seconds=elapsed_before + time.monotonic() - start,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                        lr={g['group_name']: g['lr'] for g in optimizer.param_groups},
                    )
                    stop = stop_after_steps is not None and step >= stop_after_steps
                    finished = tokens == c['target_tokens']
                    should_eval = step % c['eval_interval'] == 0 or finished or stop
                    should_checkpoint = step % c['checkpoint_interval'] == 0 or finished or stop
                    if should_eval:
                        row['router_stats_last_microbatch'] = model.router_stats()
                        row['validation_ce'] = evaluate_stream(
                            model, validation, c['eval_sequences'], c['microbatch'], device, amp,
                        )
                        if row['validation_ce'] < best:
                            best = row['validation_ce']
                            if not finished:
                                best_state = build_checkpoint_state(
                                    model,
                                    optimizer,
                                    c,
                                    identity,
                                    step=step,
                                    tokens=tokens,
                                    best=best,
                                    elapsed_seconds=elapsed_before + time.monotonic() - start,
                                    committed_sampler=committed_sampler,
                                    cuda=cuda,
                                    migration_record=migration_record,
                                    include_optimizer=False,
                                )
                                save_checkpoint(staged_best, best_state)
                    log.write(json.dumps(row) + '\n')
                    log.flush()
                    if step % log_interval == 0 or should_eval or should_checkpoint:
                        write_json(output / 'status.json', dict(status='running', **row))
                        print(
                            json.dumps({k: v for k, v in row.items() if k != 'router_stats_last_microbatch'}),
                            flush=True,
                        )
                    if should_checkpoint:
                        save_latest(model, optimizer)
                    if profile:
                        prof.step()
                    if stop:
                        break
        if profile:
            prof.export_chrome_trace(str(output / 'trace.json'))
            (output / 'profile.txt').write_text(
                prof.key_averages().table(
                    sort_by='self_cuda_time_total' if cuda else 'self_cpu_time_total',
                    row_limit=40,
                )
            )
        if tokens < c['target_tokens']:
            save_latest(model, optimizer)
            write_json(output / 'status.json', dict(status='paused_at_update_boundary', step=step, tokens=tokens))
            return dict(status='paused', step=step, tokens=tokens)
        if not row:
            # A crash after the final rolling checkpoint but before archival needs
            # evaluation/archival only, never another optimizer update.
            row['validation_ce'] = evaluate_stream(
                model, validation, c['eval_sequences'], c['microbatch'], device, amp,
            )
            best = min(best, row['validation_ce'])
        result = dict(
            manifest_record,
            status='completed',
            step=step,
            tokens=tokens,
            best_validation=best,
            best_checkpoint=('checkpoint_latest.pt' if row.get('validation_ce') == best else 'best.pt'),
            elapsed_seconds=elapsed_before + time.monotonic() - start,
        )
        write_json(output / 'manifest.json', result)
        write_json(output / 'result.json', result)
        write_json(output / 'status.json', dict(status='completed', step=step, tokens=tokens))

    # Release GPU allocations before CPU reload verification and archival.
    del optimizer, training_model, model
    if cuda:
        torch.cuda.empty_cache()
    archive_completed(output, expected_runs=1, factory=archive_factory)
    write_json(output / 'status.json', dict(status='completed_and_archived', step=step, tokens=tokens))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-steps', type=int)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    run(
        json.loads(args.config.read_text()),
        args.data,
        args.output,
        resume=args.resume,
        stop_after_steps=args.stop_after_steps,
        deadline=args.deadline,
        profile=args.profile,
    )


if __name__ == '__main__':
    main()
