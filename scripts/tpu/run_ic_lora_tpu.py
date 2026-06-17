"""IC-LoRA (colorization) video-to-video on TPU via torchax: resident jit'd transformers + CPU offload.

The IC-LoRA analog of run_two_stage_tpu.py, mirroring ltx_pipelines.ic_lora.ICLoraPipeline.
Both stages use the *distilled* checkpoint (no CFG, SimpleDenoiser, fixed distilled sigmas):
stage 1 generates at half resolution with the IC-LoRA fused in and the reference (e.g. greyscale)
video appended as VideoConditionByReferenceLatent; stage 2 upsamples x2 and refines (no LoRA).
With SKIP_STAGE_2 the half-res stage-1 latent is decoded directly -- the fast path to confirm the
LoRA colorizes at all before paying full-res stage 2.

Transformers are built resident on the JAX device via EagerModelBuilder and jit'd; Gemma, the VAE
encode (reference video) + decode, audio decode, and the spatial upsampler run as native CPU torch.
torchax is scoped to each denoise via `with env:` (never enabled globally).
"""

# ruff: noqa: T201
import gc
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

from ltx_core.components.noisers import GaussianNoiser
from ltx_core.loader import LTXV_LORA_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.loader.eager_model_builder import EagerModelBuilder
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator, X0Model
from ltx_core.model.transformer.modality import Modality
from ltx_pipelines.iclora_utils import (
    append_ic_lora_reference_video_conditionings,
    read_lora_reference_downscale_factor,
)
from ltx_pipelines.utils.blocks import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    AudioDecoder,
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoderConfigurator,
    VideoUpsampler,
)
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import ModalitySpec

WEIGHTS = pathlib.Path.home() / "weights"
# IC-LoRA pipeline runs the distilled checkpoint for both stages (it bundles vae/vocoder/audio_vae).
CKPT = str(WEIGHTS / "ltx-2.3-22b-distilled.safetensors")
GEMMA = str(WEIGHTS / "gemma-3-12b-it-qat-q4_0-unquantized")
COLORIZATION_LORA = str(WEIGHTS / "ltx-2.3-22b-ic-lora-colorization-0.9.safetensors")
LORA_STRENGTH = 1.0
UPSAMPLER = str(WEIGHTS / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors")
DTYPE = torch.bfloat16

# Reference (greyscale) video to colorize, appended as IC-LoRA conditioning. strength 1.0 keeps it clean.
REFERENCE_VIDEO = str(pathlib.Path.home() / "inputs" / "greyscale-cat.mp4")
REFERENCE_STRENGTH = 1.0
# This LoRA was trained on a strict prompt convention (see its model card): describe the same scene
# twice and change only the color words. Generic prompts barely trigger colorization.
# A shared monochrome "Reference shows ..." preamble; the COLORIZE clause carries the target palette.
_REF_PREAMBLE = (
    "Reference shows a fluffy long-haired cat wearing dark sunglasses sitting on a surfboard at the "
    "beach, gazing at the camera, with ocean water, distant hills and a cloud-dotted sky behind it, "
    "rendered in high-contrast monochrome with soft natural daylight. Edited shows the same scene with "
    "colors restored. "
)
_IDENTITY_TAIL = (
    " Subject identity, framing, and background geometry are identical to the reference; only color "
    "information differs between reference and edited."
)
PROMPTS = {
    # Natural palette (matches the LoRA card's intent).
    "default": _REF_PREAMBLE
    + "COLORIZE a white and cream long-haired cat with warm fur highlights wearing glossy black "
    "sunglasses, sitting on a pale surfboard over turquoise-blue ocean water, with lush green "
    "tree-covered hills in the distance and a bright blue sky dotted with soft white clouds; warm "
    "sunlight gives the scene a vivid summer beach tone." + _IDENTITY_TAIL,
    # Non-trivial palette: tests whether the prompt steers colors away from the natural default.
    "redsky": _REF_PREAMBLE + "COLORIZE a vivid cat with rich orange, golden-yellow and white fur wearing glossy black "
    "sunglasses, sitting on a pale surfboard over calm water, beneath a deep blood-red crimson sky "
    "filled with soft fluffy bright white clouds; the dramatic red sky dominates the scene while the "
    "cat's warm orange-and-white fur stands out." + _IDENTITY_TAIL,
}
PROMPT = PROMPTS[os.environ.get("LTX_PROMPT_VARIANT", "default")]
# Ablation: skip fusing the IC-LoRA (use the bare distilled weights) while keeping the reference-video
# conditioning, to isolate how much of the colorization comes from the LoRA vs the base model + prompt.
NO_LORA = os.environ.get("LTX_NO_LORA") == "1"
SEED = 42  # the LoRA card's published samples used seed 42
# Decode straight from stage 1 (the LoRA stage); the colorization happens here, so this is the
# recommended recipe ("stage-1-only native hi-res"), not a shortcut. Stage 2 has no LoRA.
SKIP_STAGE_2 = os.environ.get("LTX_SKIP_STAGE_2", "1") == "1"
# Output resolution. Near the LoRA's 960x544 training bucket, kept 3:2 to match the cat reference;
# generating far above the bucket weakens colorization (per the card).
H, W, FRAMES, FPS = 640, 960, 121, 24.0
if os.environ.get("LTX_DEV"):  # fast smoke (small res / few frames)
    H, W, FRAMES = 512, 768, 25

# The skip-stage-2 colorization recipe generates stage 1 at the OUTPUT resolution (no halving),
# near the training bucket. The two-stage path generates at half then upsamples x2.
gen_h, gen_w = (H, W) if SKIP_STAGE_2 else (H // 2, W // 2)

# Persistent compilation cache (see run_two_stage_tpu.py).
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path.home() / "jax_cache")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

env = torchax.default_env()  # NOT enabled globally; scoped to each denoise via `with env:`
cpu = torch.device("cpu")
jax_device = torch.device("jax")
print("jax devices:", jax.devices())


@contextmanager
def timed(label: str) -> Iterator[None]:
    t = time.perf_counter()
    yield
    print(f"[time] {label}: {time.perf_counter() - t:.1f}s")


def to_jax(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else env.to_xla(t)


def to_cpu(t: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.array(t.jax().astype(jnp.float32)))


def conditionings_to_jax(conds: list) -> list:
    # Conditioning tensor fields must be on jax: apply_to() combines them with the
    # jax latent state inside the denoise. The conditioning classes are mutable.
    for c in conds:
        for name, value in vars(c).items():
            if isinstance(value, torch.Tensor):
                setattr(c, name, env.to_xla(value))
    return conds


class _RawAVForward(torch.nn.Module):
    """Raw-tensor forward over both modalities, for jit (see run_two_stage_tpu.py)."""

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
        # SimpleDenoiser only -> no STG perturbations on the IC-LoRA path.
        return self.x0(video=video, audio=audio, perturbations=None)


class JittedX0Model(torch.nn.Module):
    """X0Model compiled once per shape and reused (SimpleDenoiser path, no perturbations)."""

    def __init__(self, x0: X0Model) -> None:
        super().__init__()
        self._jitted = JittableModule(_RawAVForward(x0))

    def forward(
        self,
        video: Modality | None,
        audio: Modality | None,
        perturbations: object = None,  # noqa: ARG002 -- SimpleDenoiser passes None; kept for the denoiser call signature
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if video is None or audio is None:
            raise ValueError("JittedX0Model assumes both video and audio modalities are present")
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


def build_jitted_transformer(loras: tuple[LoraPathStrengthAndSDOps, ...] = ()) -> JittedX0Model:
    builder = EagerModelBuilder(
        model_path=CKPT,
        model_class_configurator=LTXModelConfigurator,
        model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP,
        loras=loras,
    )
    return JittedX0Model(X0Model(builder.build(dtype=DTYPE)).eval())


class _RawVideoDecode(torch.nn.Module):
    def __init__(self, vae: torch.nn.Module) -> None:
        super().__init__()
        self.vae = vae

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.vae(latent, generator=None)


class JittedVideoDecoder(torch.nn.Module):
    """VAE video decode jit'd on the JAX device. decode_to_cpu() must run inside `with env:`."""

    def __init__(self) -> None:
        super().__init__()
        vae = (
            EagerModelBuilder(
                model_path=CKPT,
                model_class_configurator=VideoDecoderConfigurator,
                model_sd_ops=VAE_DECODER_COMFY_KEYS_FILTER,
            )
            .build(dtype=DTYPE)
            .eval()
        )
        self._jitted = JittableModule(_RawVideoDecode(vae))

    def decode_to_cpu(self, latent: torch.Tensor) -> torch.Tensor:
        decoded = self._jitted(latent)  # (1, 3, F, H, W) on jax
        rgb = decoded[0].permute(1, 2, 3, 0).add(1.0).mul(0.5).clamp(0.0, 1.0)
        return to_cpu(rgb)


def build_reference_conditionings(height: int, width: int) -> list:
    """Encode the reference video (CPU) into a VideoConditionByReferenceLatent, moved to jax."""
    scale = read_lora_reference_downscale_factor(COLORIZATION_LORA)
    print(f"reference_downscale_factor (from LoRA metadata): {scale}")

    def _build(enc: object) -> list:
        conds: list = []
        append_ic_lora_reference_video_conditionings(
            conds,
            video_conditioning=[(REFERENCE_VIDEO, REFERENCE_STRENGTH)],
            height=height,
            width=width,
            num_frames=FRAMES,
            video_encoder=enc,
            dtype=DTYPE,
            device=cpu,
            reference_downscale_factor=scale,
            conditioning_attention_strength=1.0,
            conditioning_attention_mask=None,
        )
        return conds

    return conditionings_to_jax(image_conditioner(_build))


# --- CPU stages (native torch) ---
prompt_encoder = PromptEncoder(checkpoint_path=CKPT, gemma_root=GEMMA, dtype=DTYPE, device=cpu)
image_conditioner = ImageConditioner(checkpoint_path=CKPT, dtype=DTYPE, device=cpu)
audio_decoder = AudioDecoder(checkpoint_path=CKPT, dtype=torch.float32, device=cpu)
video_decoder = JittedVideoDecoder()

# --- stage-1 transformer resident on jax, with the colorization IC-LoRA fused (unless ablating) ---
stage1_loras = () if NO_LORA else (LoraPathStrengthAndSDOps(COLORIZATION_LORA, LORA_STRENGTH, LTXV_LORA_RENAMING_MAP),)
print(f"building stage-1 transformer ({'NO LoRA (ablation)' if NO_LORA else '+colorization IC-LoRA'}) on jax...")
with timed("build stage-1 transformer"):
    stage1_transformer = build_jitted_transformer(loras=stage1_loras)

stage1 = DiffusionStage(checkpoint_path=CKPT, dtype=DTYPE, device=jax_device)
stage2 = DiffusionStage(checkpoint_path=CKPT, dtype=DTYPE, device=jax_device)

# --- CPU: text encode + noiser ---
with timed("gemma text encode (CPU)"):
    (ctx_p,) = prompt_encoder([PROMPT])
v_context_p, a_context_p = to_jax(ctx_p.video_encoding), to_jax(ctx_p.audio_encoding)
generator = torch.Generator(device=cpu).manual_seed(SEED)
noiser = GaussianNoiser(generator=generator)

stage1_sigmas = to_jax(DISTILLED_SIGMAS.to(dtype=torch.float32, device=cpu))
stage1_conditionings = build_reference_conditionings(gen_h, gen_w)

# --- stage 1: distilled denoise on jax with the IC-LoRA + reference video ---
print(f"stage 1: denoising {gen_w}x{gen_h} ({len(DISTILLED_SIGMAS) - 1} distilled steps) on jax...")
with timed("stage 1 denoise (compile + steps)"), env:
    v1, a1 = stage1.run(
        transformer=stage1_transformer,
        denoiser=SimpleDenoiser(v_context=v_context_p, a_context=a_context_p),
        sigmas=stage1_sigmas,
        noiser=noiser,
        width=gen_w,
        height=gen_h,
        frames=FRAMES,
        fps=FPS,
        video=ModalitySpec(context=v_context_p, conditionings=stage1_conditionings),
        audio=ModalitySpec(context=a_context_p),
    )
    v1_latent_cpu = to_cpu(v1.latent[:1])
    a1_latent_cpu = to_cpu(a1.latent)

if SKIP_STAGE_2:
    print("SKIP_STAGE_2: decoding the stage-1 latent directly (colorization is a stage-1-only LoRA).")
    final_video_latent = v1.latent
    final_audio_latent_cpu = a1_latent_cpu
    out_w, out_h = gen_w, gen_h
else:
    # --- spatial upsample on CPU, then back to jax ---
    upsampler = VideoUpsampler(checkpoint_path=CKPT, upsampler_path=UPSAMPLER, dtype=torch.float32, device=cpu)
    print("upsampling latent (CPU)...")
    with timed("spatial upsample (CPU)"):
        upscaled_cpu = upsampler(v1_latent_cpu)
    upscaled = to_jax(upscaled_cpu.to(DTYPE))

    stage2_sigmas = to_jax(STAGE_2_DISTILLED_SIGMAS.to(dtype=torch.float32, device=cpu))
    noise_scale = STAGE_2_DISTILLED_SIGMAS[0].item()

    # free stage 1 before building stage 2 (one transformer resident at a time at full res).
    del stage1_transformer
    gc.collect()
    print("building stage-2 transformer (no LoRA) on jax...")
    with timed("build stage-2 transformer"):
        stage2_transformer = build_jitted_transformer()

    print(f"stage 2: refining {W}x{H} ({len(STAGE_2_DISTILLED_SIGMAS) - 1} distilled steps) on jax...")
    with timed("stage 2 denoise (compile + steps)"), env:
        v2, a2 = stage2.run(
            transformer=stage2_transformer,
            denoiser=SimpleDenoiser(v_context=v_context_p, a_context=a_context_p),
            sigmas=stage2_sigmas,
            noiser=noiser,
            width=W,
            height=H,
            frames=FRAMES,
            fps=FPS,
            video=ModalitySpec(context=v_context_p, conditionings=[], noise_scale=noise_scale, initial_latent=upscaled),
            audio=ModalitySpec(context=a_context_p, noise_scale=noise_scale, initial_latent=a1.latent),
        )
        final_audio_latent_cpu = to_cpu(a2.latent)
    final_video_latent = v2.latent
    out_w, out_h = W, H

print("denoise done. video latent:", tuple(final_video_latent.shape))

# --- video VAE decode jit'd on jax; audio decode on CPU ---
with timed("video decode (jit, jax)"), env:
    video_frames = video_decoder.decode_to_cpu(final_video_latent)
with timed("audio decode + encode (CPU)"):
    audio = audio_decoder(final_audio_latent_cpu)
    encode_video(
        video=iter([video_frames]), fps=FPS, audio=audio, output_path="/tmp/out_ic_lora.mp4", video_chunks_number=1
    )
print(f"wrote /tmp/out_ic_lora.mp4 ({out_w}x{out_h}, {FRAMES} frames)")
