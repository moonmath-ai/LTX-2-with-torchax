"""One-stage text-to-video on TPU via torchax: resident transformer + CPU offload.

A thin driver that replaces TI2VidOneStagePipeline.__call__'s single-device
orchestration with an explicit CPU<->jax split. The 22B transformer is built
resident on the JAX device via EagerModelBuilder and denoised on-chip; Gemma,
the VAE encode/decode, audio decode, scheduler, and RNG run as native CPU torch.
Tensors are moved across the boundary explicitly (contexts CPU->jax before
denoise, latent jax->CPU before decode).

torchax is NOT enabled globally: it is scoped to the denoise via ``with env:``.
This is deliberate -- once any jax op runs, a later ``disable_temporarily()``
no longer fully unwinds the torchax TorchFunctionMode, so a subsequent CPU
safetensors load (e.g. building the VAE decoder after denoise) gets intercepted
and fails. Keeping CPU as the default and entering torchax only around the
on-chip work avoids that entirely.

This is the safe split (only the proven transformer on-chip); promote more
stages onto jax later via the builder-injection seams. The transformer forward
is jit'd (JittedX0Model), so the denoise steps are cheap after one compile.
"""

# ruff: noqa: T201
import os
import pathlib
import time
from collections.abc import Iterator
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchax
from torchax.interop import JittableModule

from ltx_core.components.guiders import MultiModalGuiderParams, create_multimodal_guider_factory
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.loader.eager_model_builder import EagerModelBuilder
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator, X0Model
from ltx_core.model.transformer.modality import Modality
from ltx_pipelines.utils import combined_image_conditionings
from ltx_pipelines.utils.blocks import AudioDecoder, DiffusionStage, ImageConditioner, PromptEncoder, VideoDecoder
from ltx_pipelines.utils.denoisers import FactoryGuidedDenoiser
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import ModalitySpec

WEIGHTS = pathlib.Path.home() / "weights"
CKPT = str(WEIGHTS / "ltx-2.3-22b-dev.safetensors")
GEMMA = str(WEIGHTS / "gemma-3-12b-it-qat-q4_0-unquantized")
DTYPE = torch.bfloat16

# With the jit'd transformer the denoise steps are nearly free (one compile,
# then ~ms/step), so use a real config. The remaining costs are the one-time
# compile, Gemma on CPU, and the CPU VAE decode.
PROMPT = "a cat surfing a wave"
NEG = "worst quality, blurry"
SEED = 0
H, W, FRAMES, FPS = 512, 512, 49, 24.0
STEPS = 30

# Persistent compilation cache: the ~60 s transformer compile is written to disk
# and reused by any *later process* at the same shape (a new prompt at the same
# resolution is a cache hit; a different resolution recompiles). In-process reuse
# across denoise steps / prompts already happens via JittableModule.
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path.home() / "jax_cache")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

env = torchax.default_env()  # NOT enabled globally; scoped to the denoise via `with env:`
cpu = torch.device("cpu")
print("jax devices:", jax.devices())


@contextmanager
def timed(label: str) -> Iterator[None]:
    t = time.perf_counter()
    yield
    print(f"[time] {label}: {time.perf_counter() - t:.1f}s")


def to_jax(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else env.to_xla(t)


def to_cpu(t: torch.Tensor) -> torch.Tensor:
    # Pull the jax array to host as a plain float32 CPU torch tensor. (env.j2t_copy
    # returns a torchax tensor still on jax:0, not a real CPU tensor, so it does
    # not detach the result from the torchax env -- the numpy round-trip does.)
    # float32, not bf16: numpy/torch.from_numpy cannot ingest ml_dtypes.bfloat16,
    # and the CPU decoders run in float32 (CPU's natural dtype; bf16 conv mixes
    # dtypes and is slow), so the latent feeds them directly.
    return torch.from_numpy(np.array(t.jax().astype(jnp.float32)))


class _RawAVForward(torch.nn.Module):
    """Raw-tensor forward over both modalities, for jit.

    The denoiser calls the transformer with `Modality` dataclasses + a
    `BatchedPerturbationConfig`, none of which are jax pytrees. JittableModule
    needs raw tensor inputs (and passes the params as a traced pytree input
    instead of closing over ~26 GB of constants, which would OOM the compile).
    This rebuilds the modalities from their tensor fields inside the traced
    region. Assumes the cfg-only path: no STG perturbations, no attention/context
    masks, both modalities enabled.
    """

    def __init__(self, x0: X0Model) -> None:
        super().__init__()
        self.x0 = x0

    def forward(
        self,
        v_latent: torch.Tensor,
        v_sigma: torch.Tensor,
        v_timesteps: torch.Tensor,
        v_positions: torch.Tensor,
        v_context: torch.Tensor,
        a_latent: torch.Tensor,
        a_sigma: torch.Tensor,
        a_timesteps: torch.Tensor,
        a_positions: torch.Tensor,
        a_context: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        video = Modality(
            latent=v_latent, sigma=v_sigma, timesteps=v_timesteps, positions=v_positions, context=v_context
        )
        audio = Modality(
            latent=a_latent, sigma=a_sigma, timesteps=a_timesteps, positions=a_positions, context=a_context
        )
        return self.x0(video=video, audio=audio, perturbations=BatchedPerturbationConfig.empty(v_latent.shape[0]))


class JittedX0Model(torch.nn.Module):
    """X0Model whose forward is compiled once (per shape) and reused each step.

    Matches the call signature the denoiser uses (`video=, audio=, perturbations=`)
    so it drops into `DiffusionStage.run`, but routes through a JittableModule so
    the ~80 denoise forwards run the compiled XLA program (~52 ms) instead of
    eager per-op dispatch (~42 s).
    """

    def __init__(self, x0: X0Model) -> None:
        super().__init__()
        self._jitted = JittableModule(_RawAVForward(x0))

    def forward(
        self, video: Modality | None, audio: Modality | None, perturbations: BatchedPerturbationConfig
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if video is None or audio is None:
            raise ValueError("JittedX0Model assumes both video and audio modalities are present")
        if any(p.perturbations for p in perturbations.perturbations):
            raise ValueError("JittedX0Model assumes no perturbations (cfg-only path)")
        return self._jitted(
            video.latent,
            video.sigma,
            video.timesteps,
            video.positions,
            video.context,
            audio.latent,
            audio.sigma,
            audio.timesteps,
            audio.positions,
            audio.context,
        )


# CPU stages (native torch, default SingleGPUModelBuilder). device=cpu.
# Encode/text run in bf16 (they feed the bf16 transformer); the decoders run in
# float32 (CPU's natural dtype -- bf16 convs mix dtypes and error, see vocoder).
CPU_DECODE_DTYPE = torch.float32
prompt_encoder = PromptEncoder(checkpoint_path=CKPT, gemma_root=GEMMA, dtype=DTYPE, device=cpu)
image_conditioner = ImageConditioner(checkpoint_path=CKPT, dtype=DTYPE, device=cpu)
video_decoder = VideoDecoder(checkpoint_path=CKPT, dtype=CPU_DECODE_DTYPE, device=cpu)
audio_decoder = AudioDecoder(checkpoint_path=CKPT, dtype=CPU_DECODE_DTYPE, device=cpu)

# Resident transformer on the JAX device.
print("building resident transformer on jax...")
transformer_builder = EagerModelBuilder(
    model_path=CKPT,
    model_class_configurator=LTXModelConfigurator,
    model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
)
with timed("build transformer (load 43GB -> jax)"):
    transformer = JittedX0Model(X0Model(transformer_builder.build(dtype=DTYPE)).eval())

# DiffusionStage drives run() with the pre-built transformer; device=jax so its
# latent states are built on-chip. We pass the transformer to run() directly.
jax_device = torch.device("jax")
stage = DiffusionStage(checkpoint_path=CKPT, dtype=DTYPE, device=jax_device)
scheduler = LTX2Scheduler()

# --- CPU (torchax inactive): text encode + conditioning + sigmas + noiser ---
with timed("gemma text encode (CPU)"):
    ctx_p, ctx_n = prompt_encoder([PROMPT, NEG])
conditionings = image_conditioner(
    lambda enc: combined_image_conditionings(images=[], height=H, width=W, video_encoder=enc, dtype=DTYPE, device=cpu)
)
sigmas_cpu = scheduler.execute(steps=STEPS).to(dtype=torch.float32, device=cpu)
generator = torch.Generator(device=cpu).manual_seed(SEED)

noiser = GaussianNoiser(generator=generator)

# --- move contexts CPU -> jax ---
v_context_p, a_context_p = to_jax(ctx_p.video_encoding), to_jax(ctx_p.audio_encoding)
v_context_n, a_context_n = to_jax(ctx_n.video_encoding), to_jax(ctx_n.audio_encoding)
sigmas = to_jax(sigmas_cpu)

video_guider_factory = create_multimodal_guider_factory(
    params=MultiModalGuiderParams(cfg_scale=3.0), negative_context=v_context_n
)
audio_guider_factory = create_multimodal_guider_factory(
    params=MultiModalGuiderParams(cfg_scale=3.0), negative_context=a_context_n
)

# --- denoise on jax (torchax active only inside this block) ---
print("denoising on jax...")
with timed("denoise (jit compile + steps)"), env:
    video_state, audio_state = stage.run(
        transformer=transformer,
        denoiser=FactoryGuidedDenoiser(
            v_context=v_context_p,
            a_context=a_context_p,
            video_guider_factory=video_guider_factory,
            audio_guider_factory=audio_guider_factory,
        ),
        sigmas=sigmas,
        noiser=noiser,
        width=W,
        height=H,
        frames=FRAMES,
        fps=FPS,
        video=ModalitySpec(context=v_context_p, conditionings=conditionings),
        audio=ModalitySpec(context=a_context_p),
    )
    video_latent = to_cpu(video_state.latent)
    audio_latent = to_cpu(audio_state.latent)
print("denoise done. video latent:", tuple(video_latent.shape))

# --- decode on CPU (torchax inactive) ---
# video_decoder returns a lazy iterator; the VAE decode actually runs inside
# encode_video as it consumes chunks, so time the whole decode+encode together.
with timed("decode video+audio + encode (CPU)"):
    video = video_decoder(video_latent, None, generator=generator)
    audio = audio_decoder(audio_latent)
    encode_video(video=video, fps=FPS, audio=audio, output_path="/tmp/out.mp4", video_chunks_number=1)
print("wrote /tmp/out.mp4")
