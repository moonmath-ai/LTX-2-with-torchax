"""Smoke test (torchax): real LTX-2 model components execute on a TPU via PyTorch -> JAX.

torchax port of tpu_smoke.py. No weights needed (random init). Proves the compute
path (FFN + SDPA attention) runs on the chip and that a real transformer block
constructs on the JAX device. Run after `uv sync`:
    uv run python scripts/tpu/tpu_smoke_torchax.py

Validated on v7 / Ironwood (tpu7x) with no workarounds, unlike the torch_xla path.
"""
# ruff: noqa: T201 -- this is a diagnostic script; prints are the intended output.

import jax
import jax.numpy as jnp
import torch
import torch.nn.functional as F
import torchax

from ltx_core.model.transformer.feed_forward import FeedForward
from ltx_core.model.transformer.transformer import BasicAVTransformerBlock, TransformerConfig

torchax.enable_globally()  # torch ops on device='jax' now lower through JAX onto the TPU.


def finite(t: torch.Tensor) -> bool:
    # Force the lazy JAX graph to execute and reduce to a host bool.
    return bool(jnp.isfinite(t.jax().astype(jnp.float32)).all())


dev, dt = "jax", torch.bfloat16
print("jax devices:", jax.devices())

# 1) A real ltx_core module (FeedForward) running on the TPU.
ff = FeedForward(512, 512).to(dev).to(dt)
y = ff(torch.randn(2, 128, 512, device=dev, dtype=dt))
print("FeedForward:", tuple(y.shape), "finite=", finite(y))

# 2) The exact attention math the model uses (PytorchAttention -> SDPA) on TPU.
b, h, s, d = 2, 8, 128, 64
q, k, v = (torch.randn(b, h, s, d, device=dev, dtype=dt) for _ in range(3))
o = F.scaled_dot_product_attention(q, k, v)
print("SDPA attention:", tuple(o.shape), "finite=", finite(o))

# 3) A real transformer block constructed and materialized on the JAX device.
cfg = TransformerConfig(dim=512, heads=8, d_head=64, context_dim=512)
block = BasicAVTransformerBlock(video=cfg).to(dev).to(dt)
nparams = sum(p.numel() for p in block.parameters())
print(
    "BasicAVTransformerBlock: built on",
    dev,
    "| params=",
    nparams,
    "| p0 finite=",
    finite(next(block.parameters()).flatten()[:1]),
)
print("ALL OK")
