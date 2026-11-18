"""Verified checkpoint archival, recovery checks and managed experiment execution."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch


FORMAT = 'mini_gpt_weights_v1'
OPTIMIZER_KEYS = {'optimizer', 'optimizers', 'optimizer_state_dict',
                  'optimizer_states', 'muon_optimizer', 'adamw_optimizer'}
PRIMARY = {'checkpoint.pt', 'checkpoint_latest.pt', 'latest.pt', 'final.pt', 'model.pt'}
PROTECTED = {'verification', 'recovery', 'exact_resume', 'resume_tests'}


class ArchiveError(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _json_write(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        _sync_dir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def study_lock(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.checkpoint_archive.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ArchiveError('Another managed training/archive process holds this study lock') from error
        try:
            yield root
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def _equal(a, b, label='checkpoint'):
    if type(a) is not type(b):
        raise ArchiveError(f'{label}: type changed')
    if isinstance(a, torch.Tensor):
        if a.layout != torch.strided or b.layout != torch.strided:
            raise ArchiveError(f'{label}: unsupported tensor layout; retaining original')
        if a.dtype != b.dtype or a.shape != b.shape or a.stride() != b.stride():
            raise ArchiveError(f'{label}: dtype/shape/stride changed')
        # Includes BF16, signed zero and NaN payloads; no numeric rounding.
        raw = lambda x: x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        if raw(a) != raw(b):
            raise ArchiveError(f'{label}: tensor bytes changed')
    elif isinstance(a, dict):
        if list(a) != list(b):
            raise ArchiveError(f'{label}: keys changed')
        for key in a:
            _equal(a[key], b[key], f'{label}.{key}')
        if hasattr(a, '_metadata') or hasattr(b, '_metadata'):
            _equal(getattr(a, '_metadata', None), getattr(b, '_metadata', None), label + '._metadata')
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise ArchiveError(f'{label}: length changed')
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f'{label}[{i}]')
    elif isinstance(a, float):
        import struct
        if struct.pack('!d', a) != struct.pack('!d', b):
            raise ArchiveError(f'{label}: float changed')
    elif a != b:
        raise ArchiveError(f'{label}: metadata changed')


def _optimizer_keys(state):
    keys = set(state) & OPTIMIZER_KEYS
    for key, value in state.items():
        # Support separately named optimizer state_dicts; never touch config/model.
        if key not in {'model', 'config', 'protocol'} and isinstance(value, dict):
            if {'state', 'param_groups'} <= set(value):
                keys.add(key)
    return sorted(keys)


def require_resumable(state):
    """Call BEFORE loading model/optimizer in a new runner's resume path."""
    if state.get('_archive', {}).get('resume_supported') is False or not _optimizer_keys(state):
        raise ArchiveError('Weights-only archive: exact resume is unavailable. Explicitly start a new optimizer for a new training run.')
    return state


def default_factory(state):
    """Current root GPT/ModernGPT only; frozen/custom models need --factory."""
    config = state.get('config', {})
    model_config = config.get('model', config)
    architecture = str(config.get('architecture', 'GPT')).lower()
    if architecture in {'modern', 'moderngpt'}:
        from models.gpt import ModernGPT as Model
    elif architecture in {'gpt', 'original'}:
        from models.gpt import GPT as Model
    else:
        raise ArchiveError(f'Unsupported architecture {architecture}; supply an explicit factory')
    if 'protocol' in state and 'factors' in state['protocol']:
        raise ArchiveError('RoPE study requires its frozen model factory')
    parameters = inspect.signature(Model).parameters
    # Do not silently discard known architecture options unsupported by this class.
    for key in ('attention_bias', 'head_bias', 'learnable_rope', 'norm_type', 'norm_bias', 'rope_shared_log'):
        if key in model_config and key not in parameters:
            raise ArchiveError(f'{key} requires the matching model factory')
    model = Model(**{key: value for key, value in model_config.items() if key in parameters})
    vocab = model_config['vocab_size']
    length = min(8, config.get('context_length', 8))
    inputs = (torch.arange(length, dtype=torch.long).reshape(1, -1) % vocab,)
    return model, inputs, {}


def load_factory(spec):
    """Explicit trusted Python file:function, returning (model, args, kwargs)."""
    if spec is None:
        return default_factory
    file, function = spec.rsplit(':', 1)
    if not file.endswith('.py'):
        return getattr(importlib.import_module(file), function)
    path = Path(file).resolve()
    module_spec = importlib.util.spec_from_file_location('_checkpoint_archive_factory', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, function)


@torch.inference_mode()
def _verify_model(before, after, factory):
    # Preserve the caller's RNG stream; fixed eval inputs, no training updates.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model, args, kwargs = factory(before)
        model.cpu().eval()
        model.load_state_dict(before['model'], strict=True)
        torch.manual_seed(0)
        expected = model(*args, **kwargs)
        model.load_state_dict(after['model'], strict=True)
        torch.manual_seed(0)
        actual = model(*args, **kwargs)
        _equal(expected, actual, 'fixed_input_output')
        source = inspect.getsourcefile(type(model))
        return {'model_class': type(model).__qualname__,
                'model_source_sha256': sha256(source) if source else None,
                'factory_source_sha256': sha256(inspect.getsourcefile(factory)) if inspect.getsourcefile(factory) else None}


def _evidence(folder):
    records = []
    for name in ('result.json', 'manifest.json', 'status.json'):
        path = folder / name
        if path.exists():
            obj = json.loads(path.read_text())
            if 'status' in obj:
                records.append((path, obj))
    main = next(((p, d) for p, d in records if p.name in {'result.json', 'manifest.json'}), None)
    if (main is None or main[1]['status'] != 'completed'
            or any(d['status'] != 'completed'
                   and not (p.name == 'status.json' and d['status'] == 'completed_and_archived')
                   for p, d in records)):
        raise ArchiveError(f'{folder}: completion not established (failed/running/unknown runs stay intact)')
    config = main[1].get('config', {})
    steps = config.get('steps', config.get('max_steps', config.get('total_steps')))
    if type(steps) is not int or steps < 1:
        raise ArchiveError(f'{folder}: missing positive planned steps in completion config')
    evidence = {str(p): sha256(p) for p, _ in records}
    return steps, evidence, main[1]


def _unchanged(evidence):
    if any(not Path(p).is_file() or sha256(p) != h for p, h in evidence.items()):
        raise ArchiveError('Completion evidence changed during archival; retaining source')


def _checkpoint_files(folder):
    return sorted(p for p in folder.iterdir() if p.suffix in {'.pt', '.pth', '.ckpt'}
                  and (p.name in PRIMARY or p.name.startswith('checkpoint') or p.stem in {'best', 'final', 'latest'}))


def _preflight_file(path, steps, completion):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ArchiveError(f'{path}: linked checkpoint requires explicit alias-aware archival')
    state = _load(path)
    if not isinstance(state, dict):
        raise ArchiveError(f'{path}: unsupported checkpoint schema')
    full_state = bool(_optimizer_keys(state))
    wrapped = isinstance(state.get('model'), dict)
    raw = bool(state) and all(isinstance(v, torch.Tensor) for v in state.values())
    if not wrapped and (full_state or not raw):
        raise ArchiveError(f'{path}: missing model state_dict')
    step = state.get('step')
    if not full_state and 'step' not in state:
        if path.name in PRIMARY and not (
                completion.get('step') == steps and _artifact_hash(path, completion)):
            raise ArchiveError(f'{path}: final/latest weights need a step or a hash-bound completion record')
        return state
    if type(step) is not int or not 0 <= step <= steps:
        raise ArchiveError(f'{path}: invalid checkpoint step')
    if path.name in PRIMARY and step != steps:
        raise ArchiveError(f'{path}: final/latest step {step} does not match completed budget {steps}')
    return state


def _archive_file(path, steps, evidence, factory, completion):
    ledger_path = path.parent / 'checkpoint_archives.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'schema': 1, 'files': {}}
    old_hash = sha256(path)
    previous = ledger['files'].get(path.name)
    if previous:
        if old_hash == previous['sha256']:
            # A crash after atomic replace is recoverable from the durable receipt.
            previous['status'] = 'committed'
            _json_write(ledger_path, ledger)
            return previous
        if previous['status'] != 'verified_pending' or old_hash != previous['source_sha256']:
            raise ArchiveError(f'{path}: current hash differs from archive receipt')
        temp_name = previous['temporary_name']
        if Path(temp_name).name != temp_name or not temp_name.startswith('.' + path.name) or not temp_name.endswith('.archive.tmp'):
            raise ArchiveError('Unsafe pending temporary path in receipt')
        temp = path.parent / temp_name
        if temp.exists():
            if temp.is_symlink() or sha256(temp) != previous['sha256']:
                raise ArchiveError(f'{temp}: unexpected pending archive; manual inspection required')
            temp.unlink()  # Original full checkpoint is still intact; safely reverify.
    before = _preflight_file(path, steps, completion)
    removed = _optimizer_keys(before)
    if not removed:
        if '_archive' in before:
            raise ArchiveError(f'{path}: archive has no matching receipt; use its original verification map')
        if 'model' in before:
            _verify_model(before, before, factory)
        return {'status': 'already_weights', 'sha256': old_hash, 'bytes': path.stat().st_size, 'resume_supported': False}
    if '_archive' in before:
        raise ArchiveError(f'{path}: unexpected archive metadata on full state')
    archived = {k: v for k, v in before.items() if k not in removed}
    archived['_archive'] = {'format': FORMAT, 'resume_supported': False,
                            'source_sha256': old_hash, 'removed_fields': removed}
    fd, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.archive.tmp', dir=path.parent)
    temp = Path(name)
    pending_written = False
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(archived, stream)
            stream.flush()
            os.fsync(stream.fileno())
        reloaded = _load(temp)
        _equal({k: v for k, v in before.items() if k not in removed},
               {k: v for k, v in reloaded.items() if k != '_archive'})
        _equal(archived['_archive'], reloaded['_archive'])
        verification = _verify_model(before, reloaded, factory)
        _unchanged(evidence)
        if path.is_symlink() or path.stat().st_nlink != 1 or sha256(path) != old_hash:
            raise ArchiveError('Source changed during verification; no replacement performed')
        receipt = {'status': 'verified_pending', 'source_sha256': old_hash,
                   'sha256': sha256(temp), 'source_bytes': path.stat().st_size,
                   'bytes': temp.stat().st_size, 'removed_fields': removed,
                   'resume_supported': False, 'all_retained_fields_bitwise_equal': True,
                   'strict_model_load': True, 'fixed_input_output_bitwise_equal': True,
                   'completion_evidence': evidence, 'temporary_name': temp.name,
                   'verification_implementation': verification, 'time_unix': time.time()}
        ledger['files'][path.name] = receipt
        _json_write(ledger_path, ledger)  # Write-ahead receipt precedes retirement.
        pending_written = True
        _unchanged(evidence)
        if sha256(path) != old_hash:
            raise ArchiveError('Source changed before commit; original retained')
        os.replace(temp, path)
        _sync_dir(path.parent)
        receipt['status'] = 'committed'
        _json_write(ledger_path, ledger)
        return receipt
    finally:
        if not pending_written and temp.exists():
            temp.unlink()


def _artifact_hash(path, completion):
    expected = completion.get('artifact_hashes', {}).get(path.name)
    if expected is None and path.name == 'checkpoint.pt':
        expected = completion.get('checkpoint_sha256')
    return expected


def _verify_original_identity(path, completion):
    expected = _artifact_hash(path, completion)
    if expected is None:
        return
    ledger_path = path.parent / 'checkpoint_archives.json'
    previous = json.loads(ledger_path.read_text()).get('files', {}).get(path.name) if ledger_path.exists() else None
    current = sha256(path)
    if previous:
        if previous.get('source_sha256') != expected or current not in {expected, previous.get('sha256')}:
            raise ArchiveError(f'{path}: original/current artifact identity mismatch')
    elif current != expected:
        raise ArchiveError(f'{path}: checkpoint differs from completion artifact hash')


def _archive_study(root, expected_runs, factory):
    if type(expected_runs) is not int or expected_runs < 1:
        raise ArchiveError('expected_runs must be a positive integer')
    # Explicit study root only; never crawl the whole repository by default.
    folders = set()
    for dp, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not (Path(dp) / d).is_symlink()]
        if {'result.json', 'manifest.json'} & set(names) and _checkpoint_files(Path(dp)):
            folders.add(Path(dp))
    if len(folders) != expected_runs:
        raise ArchiveError(f'Expected {expected_runs} run directories, found {len(folders)}; no conversion started')
    plans = []
    for folder in sorted(folders):
        steps, evidence, completion = _evidence(folder)
        retention = folder / 'checkpoint_retention.json'
        keep = None
        if retention.exists():
            keep = json.loads(retention.read_text())
            if keep.get('keep_full_state') is not True or not keep.get('reason') or not keep.get('release_when'):
                raise ArchiveError(f'{retention}: require keep_full_state=true, reason and release_when')
            evidence[str(retention)] = sha256(retention)
        if PROTECTED & set(folder.relative_to(root).parts) and keep is None:
            raise ArchiveError(f'{folder}: verification/recovery requires an explicit retention exception')
        files = _checkpoint_files(folder)
        if not any(p.name in PRIMARY for p in files):
            raise ArchiveError(f'{folder}: missing final/latest checkpoint')
        if keep is None:
            for p in files:
                _preflight_file(p, steps, completion)
                _verify_original_identity(p, completion)
        plans.append((folder, steps, evidence, files, keep, completion))
    records = []
    for folder, steps, evidence, files, keep, completion in plans:
        _unchanged(evidence)
        if keep:
            records.append({'run': str(folder.relative_to(root)), 'status': 'retained_full_state', 'exception': keep})
            continue
        for p in files:
            receipt = _archive_file(p, steps, evidence, factory, completion)
            records.append({'checkpoint': str(p.relative_to(root)), **receipt})
    report = {'status': 'completed', 'expected_runs': expected_runs, 'records': records,
              'time_unix': time.time(), 'note': 'Historical training manifests stay unchanged. Per-run checkpoint_archives.json contains current hashes.'}
    _json_write(root / 'archive_summary.json', report)
    return report


def archive_completed(root, *, expected_runs, factory=default_factory):
    """Call only after all study workers/evaluators have joined and writers stopped."""
    with study_lock(root) as locked_root:
        try:
            return _archive_study(locked_root, expected_runs, factory)
        except Exception as error:
            _json_write(locked_root / 'archive_summary.json', {'status': 'failed', 'error': str(error), 'time_unix': time.time()})
            raise


def verify_current_checkpoint(path):
    """Validate a current archive via its durable receipt, not an obsolete raw hash."""
    path = Path(path)
    receipt = json.loads((path.parent / 'checkpoint_archives.json').read_text())['files'][path.name]
    if receipt['status'] != 'committed' or sha256(path) != receipt['sha256']:
        raise ArchiveError(f'{path}: current archive verification failed')
    return receipt


def archive_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--expected-runs', type=int, required=True)
    parser.add_argument('--factory', help='Trusted module:function or file.py:function returning (model, args, kwargs)')
    args = parser.parse_args()
    try:
        report = archive_completed(args.results_root, expected_runs=args.expected_runs, factory=load_factory(args.factory))
    except Exception as error:
        parser.exit(1, f'Archive failed; inspect archive_summary.json: {error}\n')
    print(json.dumps({'status': report['status'], 'checkpoint_records': len(report['records'])}))


def run(command, root, expected_runs, factory=None):
    if not command:
        raise ValueError('Missing foreground training command')
    with study_lock(root) as root:
        status = root / 'managed_execution.json'
        _json_write(status, {'status': 'training', 'command': command, 'time_unix': time.time()})
        try:
            result = subprocess.run(command, check=False)
        except BaseException as error:
            _json_write(status, {'status': 'training_interrupted', 'error': str(error), 'time_unix': time.time()})
            raise
        if result.returncode != 0:
            _json_write(status, {'status': 'training_failed', 'returncode': result.returncode, 'archive_started': False})
            return result.returncode if result.returncode > 0 else 1
        _json_write(status, {'status': 'archiving', 'command': command, 'time_unix': time.time()})
        try:
            report = _archive_study(root, expected_runs, factory or default_factory)
        except Exception as error:
            _json_write(root / 'archive_summary.json', {'status': 'failed', 'error': str(error), 'time_unix': time.time()})
            _json_write(status, {'status': 'archive_failed', 'error': str(error), 'training_returncode': 0})
            return 1
        _json_write(status, {'status': 'completed', 'training_returncode': 0,
                             'archive_status': report['status'], 'time_unix': time.time()})
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--expected-runs', type=int, required=True)
    parser.add_argument('--factory')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.expected_runs < 1:
        parser.error('--expected-runs must be positive')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Pass the foreground training command after --')
    try:
        code = run(command, args.results_root, args.expected_runs, load_factory(args.factory))
    except Exception as error:
        parser.exit(1, f'Managed experiment failed: {error}\n')
    if code:
        print('Training/archive did not complete; inspect managed_execution.json. No failed run is reported as archived.')
    raise SystemExit(code)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'archive':
        del sys.argv[1]
        archive_main()
    else:
        main()
