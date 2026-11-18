"""Single-GPU, token-budgeted pretraining with complete update-boundary resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F

from engines.checkpoints import archive_completed, require_resumable
from dataset.language_model_loader import TokenStream
from dataset.token_cache import digest, write_json
from .model import PretrainingGPT, archive_factory
from .optim import Optimizer


@contextmanager
def region(name, cuda):
    with torch.profiler.record_function(name):
        if cuda:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if cuda:
                torch.cuda.nvtx.range_pop()


def source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for package in ('models', 'tokenization', 'dataset', 'engines', 'kernels', 'pretraining'):
        paths += sorted((root / package).glob('*.py'))
    return {str(p.relative_to(root)): digest(p) for p in paths}


def atomic_checkpoint(path, state):
    temporary = path.with_suffix('.pending.pt')
    torch.save(state, temporary)
    loaded = torch.load(temporary, map_location='cpu', weights_only=False, mmap=True)
    if loaded['step'] != state['step'] or loaded['config'] != state['config']:
        raise RuntimeError('Checkpoint metadata verification failed')
    # Check the complete serialized model and optimizer, including RNG/cursors.
    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b
    if not equal(state, loaded):
        raise RuntimeError('Checkpoint content verification failed')
    del loaded
    temporary.replace(path)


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


def lr_factor(tokens, total, warmup, minimum=.1):
    if tokens <= warmup:
        return tokens / max(1, warmup)
    progress = min(1., (tokens - warmup) / max(1, total - warmup))
    return minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * progress))


def continuation_multiplier(tokens, plan):
    start, end = plan['start_tokens'], plan['end_tokens']
    final = plan['end_multiplier']
    if not (0 <= start < end and 0 < final <= 1):
        raise ValueError('Invalid LR comparison interval or multiplier')
    progress = min(1., max(0., (tokens-start)/(end-start)))
    return 1. - (1.-final)*progress


def run(config, manifest, output, *, resume=False, stop_after_steps=None,
        deadline=None, profile=False):
    c = dict(config)
    for key in ('target_tokens', 'context_length', 'batch_tokens', 'microbatch', 'eval_sequences'):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be positive integer')
    if c['batch_tokens'] % c['context_length']:
        raise ValueError('Effective batch must contain whole sequences')
    c['steps'] = math.ceil(c['target_tokens'] / c['batch_tokens'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    device = torch.device(c.get('device', 'cuda'))
    cuda = device.type == 'cuda'
    if c.get('bf16', True) and (not cuda or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 run requires a supported CUDA device')
    torch.set_num_threads(c.get('cpu_threads', 4))
    torch.manual_seed(c['seed'])
    random.seed(c['seed'])
    if cuda:
        torch.cuda.manual_seed_all(c['seed'])
        torch.backends.cuda.matmul.allow_tf32 = True
    data = TokenStream(manifest, 'train', c['context_length'], c['seed'])
    validation = TokenStream(manifest, 'validation', c['context_length'], 123456)
    if data.manifest['tokenizer']['vocab_size'] != c['model']['vocab_size']:
        raise ValueError('Model/tokenizer vocabulary mismatch')
    identity = dict(data_sha256=digest(manifest), source_sha256=source_identity(),
                    torch=str(torch.__version__), device_type=device.type)
    tokenizer_hash = data.manifest['tokenizer'].get('merges_sha256') or data.manifest['tokenizer'].get('sha256')
    if tokenizer_hash:
        identity['tokenizer_sha256'] = tokenizer_hash
    model = PretrainingGPT(c['model'], backend=c['backend'],
        activation_checkpointing=c['activation_checkpointing'],
        moe_backend=c.get('moe_backend', 'reference'),
        compile_ffn=c.get('compile_ffn', False)).to(device)
    optimizer = Optimizer(model, muon_lr=c['muon_lr'], aux_lr=c['aux_lr'],
        router_lr=c['router_lr'], router_optimizer=c['router_optimizer'], fused=c.get('fused', True))
    step, tokens, best, elapsed_before = 0, 0, float('inf'), 0.
    migration_record = None
    staged_best = output / '.development-best.pt'
    best_path = output / 'best.pt'
    if resume:
        saved = torch.load(output / 'checkpoint_latest.pt', map_location='cpu', weights_only=False)
        require_resumable(saved)
        if saved['config'] != c or saved['identity'] != identity:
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
    training_model = torch.compile(model) if c.get('compile', False) else model
    amp = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                 enabled=c.get('bf16', True))
    start = time.monotonic()
    manifest_record = dict(status='running', config=c, identity=identity,
        parameters=sum(p.numel() for p in model.parameters()),
        communication='not applicable: one GPU, no distributed collectives',
        initialized_from='scratch', packed_documents=True)
    if migration_record is not None:
        manifest_record['execution_migration'] = migration_record
    write_json(output / 'manifest.json', manifest_record)
    committed_sampler = data.state_dict()

    def checkpoint_state(include_optimizer=True):
        state = dict(model=model.state_dict(), config=c, identity=identity,
                     step=step, tokens=tokens, best_validation=best,
                     elapsed_seconds=elapsed_before + time.monotonic()-start)
        if migration_record is not None:
            state['execution_migration'] = migration_record
        if include_optimizer:
            state.update(optimizer=optimizer.state_dict(), sampler=committed_sampler,
                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state_all() if cuda else [])
        else:
            state.update(resume_supported=False, format='weights_only', role='development_best')
        return state

    def save_latest():
        atomic_checkpoint(output / 'checkpoint_latest.pt', checkpoint_state())
        if staged_best.exists():
            staged_best.replace(best_path)

    @torch.no_grad()
    def evaluate():
        model.eval()
        validation.cursor, validation.epoch = 0, None
        loss, count = 0., 0
        for first in range(0, c['eval_sequences'], c['microbatch']):
            x, y = validation.batch(min(c['microbatch'], c['eval_sequences'] - first))
            with amp():
                logits = model(x.to(device))
                value = F.cross_entropy(logits.float().flatten(0, 1), y.to(device).flatten(), reduction='sum')
            loss += value.item()
            count += y.numel()
        model.train()
        return loss / count

    def prepare_update(remaining):
        count = min(c['batch_tokens'], remaining)
        B = math.ceil(count / c['context_length'])
        with region('data_loading', False):
            x, y = data.batch(B)
            if y.numel() > count:
                y.flatten()[count:] = -100
            if cuda:
                x, y = x.pin_memory(), y.pin_memory()
            return x, y, count, data.state_dict()

    profiler = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU] +
                 ([torch.profiler.ProfilerActivity.CUDA] if cuda else []),
                 record_shapes=True, profile_memory=True) if profile else nullcontext())
    row = {}
    # The future may advance the reader. Checkpoints store only the consumed
    # update's cursor, so unconsumed prefetched batches replay exactly on resume.
    with ThreadPoolExecutor(max_workers=1) as pool, profiler as prof:
        future = pool.submit(prepare_update, c['target_tokens'] - tokens) if tokens < c['target_tokens'] else None
        with (output / 'metrics.jsonl').open('a') as log:
            while tokens < c['target_tokens']:
                if (output / 'STOP_REQUESTED').exists():
                    break
                if deadline is not None and time.time() >= deadline:
                    break
                update_start = time.monotonic()
                x_cpu, y_cpu, count, next_sampler = future.result()
                remaining = c['target_tokens'] - tokens - count
                if remaining:
                    future = pool.submit(prepare_update, remaining)
                factor = lr_factor(tokens + count, c['target_tokens'], c['warmup_tokens'])
                if 'lr_comparison' in c:
                    factor *= continuation_multiplier(tokens + count, c['lr_comparison'])
                for group in optimizer.param_groups:
                    group['lr'] = group['peak_lr'] * factor
                optimizer.zero_grad(set_to_none=True)
                sums = torch.zeros(2, device=device)
                with region('training_step', cuda):
                    for first in range(0, len(x_cpu), c['microbatch']):
                        with region('H2D', cuda):
                            x = x_cpu[first:first+c['microbatch']].to(device, non_blocking=True)
                            y = y_cpu[first:first+c['microbatch']].to(device, non_blocking=True)
                        valid = min(y.numel(), count-first*c['context_length'])
                        with region('forward', cuda), amp():
                            logits, aux = training_model(x, return_aux_loss=True)
                            ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                                 reduction='sum', ignore_index=-100)
                            loss = ce/count + c['moe_aux_weight'] * aux * valid/count
                        with region('backward', cuda):
                            loss.backward()
                        sums += torch.stack((ce.detach(), aux.detach()*valid))
                    with region('optimizer', cuda):
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c['clip_norm'],
                                                             error_if_nonfinite=True)
                        if not torch.isfinite(sums).all():
                            raise RuntimeError('Non-finite loss')
                        optimizer.step()
                if cuda:
                    torch.cuda.synchronize()
                tokens += count
                step += 1
                committed_sampler = next_sampler
                seconds = time.monotonic() - update_start
                row = dict(step=step, tokens=tokens, train_ce=(sums[0]/count).item(),
                    router_aux=(sums[1]/count).item(), grad_norm=norm.item(),
                    update_seconds=seconds, tokens_per_second=count/seconds,
                    elapsed_seconds=elapsed_before + time.monotonic()-start,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                    lr={g['group_name']:g['lr'] for g in optimizer.param_groups})
                stop = stop_after_steps is not None and step >= stop_after_steps
                finished = tokens == c['target_tokens']
                if step % c['eval_interval'] == 0 or finished or stop:
                    row['router_stats_last_microbatch'] = model.router_stats()
                    row['validation_ce'] = evaluate()
                    if row['validation_ce'] < best:
                        best = row['validation_ce']
                        if not finished:
                            atomic_checkpoint(staged_best, checkpoint_state(False))
                log.write(json.dumps(row) + '\n')
                log.flush()
                write_json(output / 'status.json', dict(status='running', **row))
                print(json.dumps({k:v for k,v in row.items() if k != 'router_stats_last_microbatch'}), flush=True)
                if step % c['checkpoint_interval'] == 0 or finished or stop:
                    save_latest()
                if profile:
                    prof.step()
                if stop:
                    break
    if profile:
        prof.export_chrome_trace(str(output / 'trace.json'))
        (output / 'profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total' if cuda else 'self_cpu_time_total', row_limit=40))
    if tokens < c['target_tokens']:
        save_latest()
        write_json(output / 'status.json', dict(status='paused_at_update_boundary', step=step, tokens=tokens))
        return dict(status='paused', step=step, tokens=tokens)
    if not row:
        # A crash after the final rolling checkpoint but before archival needs
        # evaluation/archival only, never another optimizer update.
        row['validation_ce'] = evaluate()
        best = min(best, row['validation_ce'])
    result = dict(manifest_record, status='completed', step=step, tokens=tokens,
                  best_validation=best,
                  best_checkpoint=('checkpoint_latest.pt' if row.get('validation_ce') == best else 'best.pt'),
                  elapsed_seconds=elapsed_before+time.monotonic()-start)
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
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-steps', type=int)
    p.add_argument('--deadline', type=float)
    p.add_argument('--profile', action='store_true')
    a = p.parse_args()
    run(json.loads(a.config.read_text()), a.data, a.output, resume=a.resume,
        stop_after_steps=a.stop_after_steps, deadline=a.deadline, profile=a.profile)


if __name__ == '__main__':
    main()
