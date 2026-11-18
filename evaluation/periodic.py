"""CPU-only periodic development evaluation with its own output directory.

Freeze the audit's window membership once. Read an atomically published training
checkpoint through a pinned file descriptor, clone its model into RAM, then close
the mapping immediately. No optimizer or checkpoint copies accumulate on disk.
"""
import argparse
import copy
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time

from engines.checkpoints import sha256 as sha
from evaluation.final import write, clean_windows, score


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def runtime_identity():
    return {p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name('final.py'))}


def compatible_config(existing, current, migration):
    """An explicit implementation-only migration preserves the frozen protocol."""
    if existing == current:
        return existing
    old = dict(existing); new = dict(current)
    old_hashes = old.pop('implementation_sha256'); new_hashes = new.pop('implementation_sha256')
    if (old != new or migration.get('previous_config_sha256') != json_hash(existing)
            or migration.get('previous_implementation_sha256') != old_hashes
            or migration.get('current_implementation_sha256') != new_hashes
            or migration.get('selection_sha256') != existing['selection_sha256']):
        raise ValueError('Frozen periodic configuration differs outside the approved implementation migration')
    return existing


def checkpoint_source(output, snapshot, config, *, production_selection=None, microbatch_migration=None):
    """Accept only the recorded LR-only fork after verified production promotion."""
    actual = snapshot['identity']['source_sha256']; original = config['source_sha256']
    provenance = dict(training_source_sha256=actual, evaluation_source_sha256=original,
                      runtime_implementation_sha256=runtime_identity(),
                      lr_comparison=snapshot['config'].get('lr_comparison'))
    if actual == original and 'lr_comparison' not in snapshot['config']:
        return provenance
    registry_path = output/'compatible_training_sources.json'
    if production_selection is None:
        raise ValueError('Supply the production selection receipt for a migrated checkpoint')
    receipt_path = production_selection
    registry = json.loads(registry_path.read_text()); receipt = json.loads(receipt_path.read_text())
    registered_config = registry['config']
    if snapshot['config'] != registered_config:
        if microbatch_migration is None:
            raise ValueError('Supply the microbatch migration receipt for this checkpoint')
        migration_path = microbatch_migration
        migration = json.loads(migration_path.read_text())
        validate_microbatch_migration(snapshot, registered_config, migration)
        provenance['microbatch_migration_sha256'] = sha(migration_path)
    provenance['training_config_sha256'] = json_hash(snapshot['config'])
    provenance['training_microbatch'] = snapshot['config'].get('microbatch')
    changed = {key for key in set(original) | set(actual) if original.get(key) != actual.get(key)}
    if (changed != {'pretraining/train.py', 'pretraining/lr_comparison_schedule.py'}
            or registry['original_source_sha256'] != original
            or registry['source_sha256'] != actual
            or registry['selection_sha256'] != config['selection_sha256']
            or receipt.get('status') != 'verified' or receipt.get('selected_arm') != 'cooldown'
            or receipt['config'] != registered_config or receipt['source_sha256'] != actual
            or receipt['selection_sha256'] != config['selection_sha256']
            or receipt['code'] != registry['code'] or snapshot['step'] < receipt['step']
            or receipt['lr_multiplier_after_selection'] != .5):
        raise ValueError('Checkpoint does not match the approved LR-only production selection')
    code = Path(registry['code'])
    for name, expected in actual.items():
        if sha(code/name) != expected:
            raise ValueError('Approved fork source changed: '+name)
    provenance.update(compatibility_registry_sha256=sha(registry_path),
                      production_selection_sha256=sha(receipt_path), selected_lr_arm='cooldown')
    return provenance


def validate_microbatch_migration(snapshot, registered, migration):
    current = snapshot['config']
    if (migration.get('status') != 'verified'
            or migration.get('kind') != 'microbatch_only'
            or migration.get('from_config') != registered or migration.get('to_config') != current
            or not migration.get('all_preserved_fields_bitwise_equal')
            or not migration.get('optimizer_roundtrip_verified')
            or migration.get('source_sha256') != snapshot['identity']['source_sha256']
            or snapshot['step'] < migration.get('step', float('inf'))
            or {k:v for k,v in current.items() if k!='microbatch'} != {k:v for k,v in registered.items() if k!='microbatch'}
            or type(current.get('microbatch')) is not int or current['microbatch'] <= 0):
        raise ValueError('Unverified or non-microbatch training config migration')


def make_selection(audit, protocol):
    total = audit['validation_tokens']
    context = protocol['context_length']
    rows = [dict(window=i, offset=offset, count=min(context, total-1-offset))
            for i, offset in enumerate(range(0, total-1, context))]
    kept = clean_windows(rows, audit['documents'], total)
    return dict(version=1, data_sha256=audit['manifest_sha256'],
                original_protocol_sha256=json_hash(protocol), context_length=context,
                validation_token_ids=total, full_target_tokens=total-1,
                full_windows=len(rows), screened_windows=[r['window'] for r in kept],
                screened_target_tokens=sum(r['count'] for r in kept),
                excluded_document_ids=[d['id'] for d in audit['documents']
                                       if d['exclude_from_screened_subset']],
                rule='Exclude a full window if any input OR target touches an excluded document')


def next_threshold(curve, interval, target):
    latest = max(row['snapshot_tokens'] for row in curve)
    return min((latest // interval + 1) * interval, target) if latest < target else None


def throughput(metrics):
    """Recent update time, excluding historical eval/checkpoint wall-clock gaps."""
    with metrics.open('rb') as f:
        f.seek(max(0, f.seek(0, 2)-512_000))
        lines = f.read().splitlines()
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # possible partial first/last line in this bounded tail
        if 'update_seconds' in row and 'tokens_per_second' in row:
            rows.append(row)
    return statistics.median(r['tokens_per_second'] for r in rows[-100:]) if rows else None


def slowdown(baseline, current, paused=False):
    if baseline is None or current is None:
        return False
    return current < baseline * (.95 if paused else .90)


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
        while block := stream.read(8*1024*1024):
            digest.update(block)
        model = type(saved['model'])((key, value.detach().clone())
                                    for key, value in saved['model'].items())
        if hasattr(saved['model'], '_metadata'):
            model._metadata = copy.deepcopy(saved['model']._metadata)
        for key, value in model.items():
            original = saved['model'][key]
            if value.dtype != original.dtype or value.shape != original.shape or not torch.equal(value, original):
                raise ValueError('RAM snapshot verification failed: '+key)
        after = os.fstat(stream.fileno())
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Checkpoint was changed in place during capture')
        result = {k:copy.deepcopy(saved[k]) for k in ('config', 'identity', 'step', 'tokens')}
        result.update(model=model, checkpoint_sha256=digest.hexdigest(),
                      snapshot_method='pinned_inode_then_verified_RAM_clone',
                      retained_checkpoint_bytes=0)
        del saved
    gc.collect()
    return result


def export_curve(output, curve):
    curve = sorted(curve, key=lambda r:r['snapshot_tokens'])
    write(output/'curve.json', curve)
    buffer = io.StringIO()
    fields = ['step', 'training_tokens', 'screened_ce', 'full_ce', 'legacy_subset_ce',
              'screened_targets', 'selection_sha256']
    writer = csv.DictWriter(buffer, fieldnames=fields); writer.writeheader()
    for row in curve:
        writer.writerow(dict(step=row['snapshot_step'], training_tokens=row['snapshot_tokens'],
            screened_ce=row['screened_clean_context_windows']['ce'],
            full_ce=row['full_validation']['ce'], legacy_subset_ce=row['legacy_128']['ce'],
            screened_targets=row['screened_clean_context_windows']['tokens'],
            selection_sha256=row['selection_sha256']))
    temporary = output/'curve.csv.tmp'; temporary.write_text(buffer.getvalue())
    temporary.replace(output/'curve.csv')
    # Same-checkpoint low-frequency diagnostics only; the live GPU curve stays separate.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for field, label in [('screened_clean_context_windows', 'Fixed screened validation'),
                         ('full_validation', 'Full raw validation'),
                         ('legacy_128', 'Legacy subset, CPU rescore')]:
        ax.plot([r['snapshot_tokens']/1e9 for r in curve], [r[field]['ce'] for r in curve],
                marker='o', label=label)
    ax.set(xlabel='Processed training tokens (billions)', ylabel='Token-weighted CE',
           title='Fixed validation sets — independent CPU evaluation')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output/'loss_curve.tmp.svg', format='svg'); plt.close(fig)
    (output/'loss_curve.tmp.svg').replace(output/'loss_curve.svg')


def initialize(original, output, code, interval, target, threads, *, run_dir, manifest):
    audit = json.loads((original/'overlap.json').read_text())
    protocol = json.loads((original/'evaluation_tools/protocol.json').read_text())
    summary = json.loads((original/'summary.json').read_text())
    receipt = json.loads((original/'snapshot_receipt.json').read_text())
    assert audit['status'] == summary['status'] == 'completed'
    assert audit['source_files_verified'] and audit['method'] == protocol['duplicate_audit']
    assert summary['protocol_sha256'] == sha(original/'evaluation_tools/protocol.json')
    assert summary['weights_sha256'] == receipt['weights_sha256']
    assert summary['data_sha256'] == audit['manifest_sha256'] == sha(manifest)
    selection = make_selection(audit, protocol)
    selection.update(overlap_sha256=sha(original/'overlap.json'),
                     protocol_file_sha256=sha(original/'evaluation_tools/protocol.json'))
    # Verify the frozen mask reproduces the original result before importing its point.
    old_rows = [json.loads(x) for x in (original/'windows.jsonl').read_text().splitlines()]
    keep = set(selection['screened_windows'])
    computed = score([r for r in old_rows if r['window'] in keep])
    assert computed == summary['screened_clean_context_windows']
    assert score(old_rows) == summary['full_validation']
    config = dict(version=1, original_evaluation=str(original),
        run_dir=str(run_dir), manifest=str(manifest),
        code=str(code), interval_tokens=interval, target_tokens=target, cpu_threads=threads,
        device='cpu', dtype='bf16_autocast', evaluation_batch_size=1, niceness=19,
        idle_poll_seconds=60, slowdown_ratio=.90, recovery_ratio=.95,
        legacy_seed=123456, legacy_sequences=128, selection_sha256=json_hash(selection),
        source_sha256=receipt['identity']['source_sha256'],
        implementation_sha256=runtime_identity(),
        retention='Monitoring only; no model selection. RAM-only transient snapshot; preserve all small metrics. Existing locked/best/final weights remain managed by their owners.',
        resource_budget='No additional disk checkpoints; expected peak extra CPU RAM < 8GB, at most 4 compute threads; small records and SVG under 2MB through 6B.',
        training_writes=False)
    if (output/'config.json').exists():
        existing = json.loads((output/'config.json').read_text())
        migration_path = output/'implementation_migration.json'
        migration = json.loads(migration_path.read_text()) if migration_path.exists() else {}
        config = compatible_config(existing, config, migration)
        if json.loads((output/'selection.json').read_text()) != selection:
            raise ValueError('Frozen validation selection differs')
        return config, selection
    output.mkdir(parents=True, exist_ok=True); (output/'points').mkdir(exist_ok=True)
    write(output/'selection.json', selection); write(output/'config.json', config)
    baseline = {k:summary[k] for k in ('snapshot_step', 'snapshot_tokens', 'full_validation',
        'legacy_128', 'previously_unmeasured_windows', 'screened_clean_context_windows')}
    baseline.update(status='completed', selection_sha256=config['selection_sha256'],
        origin='existing_independent_evaluation', weights_sha256=summary['weights_sha256'],
        original_summary_sha256=sha(original/'summary.json'))
    write(output/'points'/f"step-{baseline['snapshot_step']:08d}.json", baseline)
    export_curve(output, [baseline])
    write(output/'status.json', dict(status='initialized', baseline_step=baseline['snapshot_step'],
                                   next_threshold_tokens=next_threshold([baseline], interval, target)))
    return config, selection


def evaluate(output, code, config, selection, threshold, baseline_tps, *, run_dir, manifest,
             production_selection=None, microbatch_migration=None):
    import numpy as np
    import torch
    from torch.nn import functional as F
    sys.path.insert(0, str(code))
    from pretraining.model import PretrainingGPT
    modules = {'pretraining.model'}
    if (code/'pretraining/data.py').is_file():
        # Score older checkpoints with the loader from their frozen source tree.
        from pretraining.data import TokenStream
        modules.add('pretraining.data')
    else:
        from dataset.language_model_loader import TokenStream
    modules.add(TokenStream.__module__)
    if TokenStream.__module__ == 'dataset.language_model_loader':
        modules.add('dataset.token_cache')
    for module in modules:
        expected = code.joinpath(*module.split('.')).with_suffix('.py').resolve()
        if Path(sys.modules[module].__file__).resolve() != expected:
            raise ValueError(f'Run the evaluator in a fresh process with the selected source: {module}')
    for name, expected in config['source_sha256'].items():
        if sha(code/name) != expected:
            raise ValueError('Production source identity changed: '+name)
    snapshot = read_snapshot(run_dir/'checkpoint_latest.pt')
    if snapshot['tokens'] < threshold:
        return None  # status may advance before the next checkpoint publication
    provenance = checkpoint_source(output, snapshot, config, production_selection=production_selection,
                                   microbatch_migration=microbatch_migration)
    if sha(manifest) != selection['data_sha256'] or snapshot['identity']['data_sha256'] != selection['data_sha256']:
        raise ValueError('Frozen validation/data identity changed')
    if snapshot['config']['context_length'] != selection['context_length']:
        raise ValueError('Context length changed')
    with torch.device('meta'):
        model = PretrainingGPT(snapshot['config']['model'], backend='sdpa',
                               moe_backend=snapshot['config'].get('moe_backend', 'reference'))
    model.load_state_dict(dict(snapshot.pop('model')), strict=True, assign=True)
    model.eval(); model.requires_grad_(False)
    if any(p.device.type != 'cpu' for p in model.parameters()):
        raise ValueError('Evaluation must be CPU-only')
    context = selection['context_length']
    stream = TokenStream(manifest, 'validation', context, config['legacy_seed'], verify=True)
    total = int(stream.ends[-1]); assert total == selection['validation_token_ids']
    tokens = torch.from_numpy(stream.read(0, total))
    legacy = set(np.random.default_rng(config['legacy_seed']).permutation((total-1)//context)[:config['legacy_sequences']].tolist())
    keep = set(selection['screened_windows']); rows=[]; start=time.monotonic(); pause_seconds=0.
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        for number, offset in enumerate(range(0, total-1, context)):
            if number % 32 == 0:
                paused = False
                while True:
                    status = json.loads((run_dir/'status.json').read_text())
                    current_tps = throughput(run_dir/'metrics.jsonl')
                    active = status.get('status') == 'running'
                    stale = time.time()-(run_dir/'status.json').stat().st_mtime > 180
                    should_yield = active and (stale or slowdown(baseline_tps, current_tps, paused))
                    write(output/'status.json', dict(status='yielding_cpu' if should_yield else 'evaluating',
                        snapshot_step=snapshot['step'], snapshot_tokens=snapshot['tokens'],
                        windows=number, total_windows=selection['full_windows'],
                        baseline_training_tps=baseline_tps, current_training_tps=current_tps,
                        elapsed_seconds=time.monotonic()-start, pause_seconds=pause_seconds))
                    if not should_yield:
                        break
                    paused=True; time.sleep(30); pause_seconds+=30
                print(json.dumps(dict(stage='evaluate', step=snapshot['step'], windows=number)), flush=True)
            end = min(offset+context, total-1)
            logits = model(tokens[offset:end].view(1,-1))
            nll = F.cross_entropy(logits.float().flatten(0,1), tokens[offset+1:end+1], reduction='none')
            if not torch.isfinite(nll).all():
                raise ValueError('Non-finite evaluation loss')
            rows.append(dict(window=number, count=end-offset, nll_sum=nll.double().sum().item()))
    result = dict(status='completed', snapshot_step=snapshot['step'], snapshot_tokens=snapshot['tokens'],
        threshold_tokens=threshold, selection_sha256=config['selection_sha256'],
        config_sha256=json_hash(config), checkpoint_sha256=snapshot['checkpoint_sha256'],
        data_sha256=selection['data_sha256'], device='cpu', dtype=config['dtype'],
        snapshot_method=snapshot['snapshot_method'], retained_checkpoint_bytes=0,
        full_validation=score(rows), legacy_128=score([r for r in rows if r['window'] in legacy]),
        previously_unmeasured_windows=score([r for r in rows if r['window'] not in legacy]),
        screened_clean_context_windows=score([r for r in rows if r['window'] in keep]),
        elapsed_seconds=time.monotonic()-start, pause_seconds=pause_seconds,
        completed_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **provenance)
    assert result['screened_clean_context_windows']['tokens'] == selection['screened_target_tokens']
    assert result['full_validation']['tokens'] == selection['full_target_tokens']
    return result


def monitor_validation(args):
    """Score published pretraining checkpoints on a fixed validation split."""
    import torch
    from dataset.language_model_loader import TokenStream
    from evaluation.final import evaluate as score_split
    from pretraining.model import PretrainingGPT

    run = args.run_dir
    training = json.loads((run/'manifest.json').read_text())
    config = training['config']
    target = args.target_tokens or config['target_tokens']
    context = config['context_length']
    data_hash = sha(args.manifest)
    if training['identity']['data_sha256'] != data_hash:
        raise ValueError('Validation manifest differs from the run data identity')
    stream = TokenStream(args.manifest, 'validation', context, verify=True, sequential=True)
    protocol = dict(run_dir=str(run.resolve()), data_sha256=data_hash, split='validation',
                    context_length=context, interval_tokens=args.interval_tokens,
                    target_tokens=target, precision='float32', device='cpu')
    protocol_path = args.output/'config.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Periodic validation protocol differs from the existing output')
    else:
        write(protocol_path, protocol)
    points = args.output/'points'
    points.mkdir(exist_ok=True)
    previous = [json.loads(p.read_text()) for p in points.glob('step-*.json')]
    latest = max((p['snapshot_tokens'] for p in previous), default=0)
    checkpoint = run/'checkpoint_latest.pt'
    while latest < target:
        due = min((latest // args.interval_tokens + 1) * args.interval_tokens, target)
        status_path = run/'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'running'}
        if checkpoint.exists() and status.get('tokens', 0) >= due:
            snapshot = read_snapshot(checkpoint)
            if snapshot['tokens'] >= due:
                if snapshot['config'] != config or snapshot['identity'] != training['identity']:
                    raise ValueError('Checkpoint does not match the selected training run')
                with torch.device('meta'):
                    model = PretrainingGPT(config['model'], backend='sdpa',
                                           moe_backend=config.get('moe_backend', 'reference'))
                model.load_state_dict(snapshot.pop('model'), strict=True, assign=True)
                result = dict(score_split(model.eval(), stream, context), **protocol,
                              snapshot_step=snapshot['step'], snapshot_tokens=snapshot['tokens'],
                              checkpoint_sha256=snapshot['checkpoint_sha256'])
                write(points/f"step-{snapshot['step']:08d}.json", result)
                print(json.dumps(result), flush=True)
                latest = snapshot['tokens']
                del model
            del snapshot
        if args.once or status['status'] != 'running' or latest >= target:
            return
        time.sleep(60)


def main():
    parser=argparse.ArgumentParser()
    for name in ('run-dir', 'manifest'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Evaluation results directory (default: RUN_DIR/eval)')
    for name in ('original', 'code', 'production-selection', 'microbatch-migration'):
        parser.add_argument('--'+name, type=Path, help='Source paths for legacy screened evaluation')
    parser.add_argument('--interval-tokens', type=int, default=500_000_000)
    parser.add_argument('--target-tokens', type=int)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--initialize-only', action='store_true')
    parser.add_argument('--once', action='store_true', help='Check once in validation mode')
    args=parser.parse_args()
    if args.interval_tokens <= 0 or (args.target_tokens is not None and args.target_tokens <= 0) or not 1 <= args.threads <= 4:
        parser.error('Positive token budgets and 1-4 CPU threads required')
    if args.original and (args.code is None or args.once):
        parser.error('Legacy screened evaluation requires --code and does not support --once')
    if not args.original and (args.initialize_only or args.code or args.production_selection or args.microbatch_migration):
        parser.error('--original is required for legacy screened evaluation options')
    if args.output is None:
        args.output = args.run_dir/'eval'
    if args.run_dir.resolve() == args.output.resolve():
        parser.error('Use an eval subdirectory or a separate output directory')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.original:
        os.nice(19)
    import torch
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not args.original:
                monitor_validation(args)
                return
            if args.target_tokens is None:
                training = json.loads((args.run_dir/'manifest.json').read_text())
                args.target_tokens = training['config']['target_tokens']
            config, selection = initialize(args.original, args.output, args.code,
                args.interval_tokens, args.target_tokens, args.threads,
                run_dir=args.run_dir, manifest=args.manifest)
            if args.initialize_only:
                return
            curve=[json.loads(p.read_text()) for p in (args.output/'points').glob('step-*.json')]
            export_curve(args.output, curve)  # repairs interrupted curve publication
            while True:
                if json.loads((args.output/'selection.json').read_text()) != selection:
                    raise ValueError('Frozen selection changed on disk')
                if json.loads((args.output/'config.json').read_text()) != config:
                    raise ValueError('Frozen configuration changed on disk')
                curve=[json.loads(p.read_text()) for p in (args.output/'points').glob('step-*.json')]
                due=next_threshold(curve, args.interval_tokens, args.target_tokens)
                if due is None:
                    write(args.output/'status.json', dict(status='completed', points=len(curve)))
                    return
                status=json.loads((args.run_dir/'status.json').read_text())
                if status.get('tokens', 0) >= due:
                    # One current checkpoint if several milestones were missed; never fake history.
                    threshold=min(status['tokens']//args.interval_tokens*args.interval_tokens, args.target_tokens)
                    baseline=throughput(args.run_dir/'metrics.jsonl')
                    result=evaluate(args.output, args.code, config, selection, threshold, baseline,
                                    run_dir=args.run_dir, manifest=args.manifest,
                                    production_selection=args.production_selection,
                                    microbatch_migration=args.microbatch_migration)
                    if result is not None:
                        result['skipped_thresholds']=list(range(due, threshold, args.interval_tokens))
                        write(args.output/'points'/f"step-{result['snapshot_step']:08d}.json", result)
                        export_curve(args.output, curve+[result])
                        print(json.dumps(result), flush=True)
                        gc.collect()
                        continue
                write(args.output/'status.json', dict(status='waiting', next_threshold_tokens=due,
                    observed_training_tokens=status.get('tokens'), completed_points=len(curve)))
                time.sleep(config['idle_poll_seconds'])
        except Exception as error:
            write(args.output/'status.json', dict(status='failed', error=repr(error), training_untouched=True))
            raise


if __name__=='__main__':
    main()
