"""Atomic file publishing, JSON serialization, and SHA-256 helpers."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def publish_file(path, mode='w', *, sync=False):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, mode) as stream:
            yield temporary, stream
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
        if sync:
            sync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path, value, *, ensure_ascii=True, allow_nan=True, sync=False):
    with publish_file(path, 'w', sync=sync) as (_, stream):
        json.dump(value, stream, indent=2, ensure_ascii=ensure_ascii, allow_nan=allow_nan)
        stream.write('\n')


def atomic_write_text(path, text, *, sync=False):
    with publish_file(path, 'w', sync=sync) as (_, stream):
        stream.write(text)
