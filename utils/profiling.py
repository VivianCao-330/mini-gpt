"""Profiler and NVTX range annotation helpers."""
from contextlib import contextmanager

import torch


@contextmanager
def region(name, cuda=False):
    with torch.profiler.record_function(name):
        if cuda:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if cuda:
                torch.cuda.nvtx.range_pop()
