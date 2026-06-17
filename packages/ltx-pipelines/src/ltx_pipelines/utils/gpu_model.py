from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeVar

import torch

from ltx_pipelines.utils.helpers import cleanup_memory

_M = TypeVar("_M", bound=torch.nn.Module)


@contextmanager
def gpu_model(model: _M) -> Iterator[_M]:
    """Context manager that yields a model and, on a CUDA build, frees it on exit.
    On exit the model's parameters and buffers are moved to the ``meta`` device,
    which immediately releases the underlying storage on **both** GPU and CPU,
    then ``cleanup_memory()`` reclaims fragmented CUDA memory.
    Usage::
        with gpu_model(build_encoder()) as encoder:
            ...  # use encoder — typed as the concrete class
        # GPU + CPU memory freed automatically
    On the torchax/JAX (TPU) path there is no CUDA: ``torch`` is the CPU build, so
    ``torch.cuda.synchronize()`` (and ``cleanup_memory()``) would raise, and there
    is no GPU allocator to eagerly reclaim. There the teardown is a no-op -- the
    model is left resident and Python GC reclaims it once the caller drops the
    reference. That also matches the load-once/keep-resident TPU flow, where eager
    eviction is exactly what we do not want.
    """
    try:
        yield model
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            # .to("meta") releases storage for all parameters/buffers regardless
            # of their original device (CUDA or CPU).
            model.to("meta")
            cleanup_memory()
