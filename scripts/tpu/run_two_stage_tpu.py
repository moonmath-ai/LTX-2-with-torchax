"""Two-stage (text/image)-to-video on TPU via torchax: resident jit'd transformers + CPU offload.

The two-stage analog of run_one_stage_tpu.py. Stage 1 denoises at half resolution
with CFG (full model); the spatial upsampler upscales the latent; stage 2 refines
at full resolution with the distilled LoRA fused in and no CFG (SimpleDenoiser, a
few fixed distilled sigmas). Both transformers are built resident on the JAX
device via EagerModelBuilder and jit'd; Gemma, the VAE encode/decode, audio
decode, and the spatial upsampler run as native CPU torch. torchax is scoped to
each denoise via `with env:` (never enabled globally) -- see run_one_stage_tpu.py
for why.

Set IMAGE to a path to run image-to-video; leave it None for text-to-video.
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

from ltx_core.components.guiders import create_multimodal_guider_factory
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.loader.eager_model_builder import EagerModelBuilder
from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator, X0Model
from ltx_core.model.transformer.modality import Modality
from ltx_pipelines.utils import combined_image_conditionings
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.blocks import (
    VAE_DECODER_COMFY_KEYS_FILTER,
    AudioDecoder,
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoderConfigurator,
    VideoUpsampler,
)
from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT, STAGE_2_DISTILLED_SIGMAS, detect_params
from ltx_pipelines.utils.denoisers import FactoryGuidedDenoiser, SimpleDenoiser
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import ModalitySpec

WEIGHTS = pathlib.Path.home() / "weights"
CKPT = str(WEIGHTS / "ltx-2.3-22b-dev.safetensors")
GEMMA = str(WEIGHTS / "gemma-3-12b-it-qat-q4_0-unquantized")
# Vanilla LTX-2.3 two-stage reference config: distilled-lora-384 @ 0.8, spatial upscaler x2-1.0.
DISTILLED_LORA = str(WEIGHTS / "ltx-2.3-22b-distilled-lora-384.safetensors")
LORA_STRENGTH = 0.8
UPSAMPLER = str(WEIGHTS / "ltx-2.3-spatial-upscaler-x2-1.0.safetensors")
DTYPE = torch.bfloat16

PROMPT = (
    "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. "
    "The fluffy-furred feline gazes directly at the camera with a relaxed expression. "
    "Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, "
    "and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring "
    "the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the "
    "refreshing atmosphere of the seaside."
)
NEG = DEFAULT_NEGATIVE_PROMPT
# Conditioning image for the first frame (image-to-video). Set to None for t2v.
IMAGE: str | None = str(pathlib.Path(__file__).resolve().parents[2] / "images" / "surfing-cat.jpg")
IMAGE_STRENGTH = 0.8
ENHANCE_PROMPT = False  # vanilla default: no Gemma prompt rewrite
SEED = 10
# Vanilla config: 1024x1536, 121 frames, 40 stage-1 steps (two-stage needs H/W divisible by 64).
H, W, FRAMES, FPS = 1024, 1536, 121, 24.0
STAGE1_STEPS = 40  # stage 2 uses the fixed STAGE_2_DISTILLED_SIGMAS
if os.environ.get("LTX_DEV"):  # fast smoke to validate the path (small res / few steps)
    H, W, FRAMES, STAGE1_STEPS = 512, 768, 25, 4

# Persistent compilation cache (see run_one_stage_tpu.py).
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
    # jax array -> plain float32 CPU torch tensor (see run_one_stage_tpu.py).
    return torch.from_numpy(np.array(t.jax().astype(jnp.float32)))


def conditionings_to_jax(conds: list) -> list:
    # The image conditionings are encoded on CPU; their tensor attributes must be
    # on jax because apply_to() combines them with the jax latent state inside the
    # denoise. Move every tensor field in place (the conditioning classes are
    # plain mutable objects).
    for c in conds:
        for name, value in vars(c).items():
            if isinstance(value, torch.Tensor):
                setattr(c, name, env.to_xla(value))
    return conds


class _RawAVForward(torch.nn.Module):
    """Raw-tensor forward over both modalities, for jit (see run_one_stage_tpu.py).

    The perturbation config is *baked* per instance: it is static across denoise
    steps (the guider's STG blocks are fixed), so each distinct config becomes its
    own compiled program with the skip-self-attention control flow constant-folded.
    """

    def __init__(self, x0: X0Model, perturbations: BatchedPerturbationConfig) -> None:
        super().__init__()
        self.x0 = x0
        self._perturbations = perturbations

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
        return self.x0(video=video, audio=audio, perturbations=self._perturbations)


class JittedX0Model(torch.nn.Module):
    """X0Model compiled once per (shape, perturbation config) and reused.

    Each denoise pass arrives with its own BatchSplitAdapter-split
    BatchedPerturbationConfig (empty for cond/uncond, the STG config for the
    perturbed pass; None for SimpleDenoiser). We bake the config into a
    per-signature JittableModule so STG (skip-self-attn at fixed blocks) traces
    correctly while every pass type still runs a cached compiled program.
    """

    def __init__(self, x0: X0Model) -> None:
        super().__init__()
        self._x0 = x0
        self._jits: dict[str, JittableModule] = {}

    def forward(
        self, video: Modality | None, audio: Modality | None, perturbations: BatchedPerturbationConfig | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if video is None or audio is None:
            raise ValueError("JittedX0Model assumes both video and audio modalities are present")
        if perturbations is None:
            perturbations = BatchedPerturbationConfig.empty(video.latent.shape[0])
        key = repr(perturbations)
        jitted = self._jits.get(key)
        if jitted is None:
            jitted = JittableModule(_RawAVForward(self._x0, perturbations))
            self._jits[key] = jitted
        return jitted(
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
    """VAE video decode jit'd on the JAX device (~100x the CPU decode).

    Enabled by removing the conv layers' weight @property aliases (which broke
    torchax's param swap). decode_to_cpu() must be called inside `with env:`.
    """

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
        # to_rgb: (3, F, H, W) -> (F, H, W, 3), [-1, 1] -> [0, 1]
        rgb = decoded[0].permute(1, 2, 3, 0).add(1.0).mul(0.5).clamp(0.0, 1.0)
        return to_cpu(rgb)


# --- CPU stages (native torch) ---
prompt_encoder = PromptEncoder(checkpoint_path=CKPT, gemma_root=GEMMA, dtype=DTYPE, device=cpu)
image_conditioner = ImageConditioner(checkpoint_path=CKPT, dtype=DTYPE, device=cpu)
# float32 on CPU (like the decoders); bf16 convs mix dtypes and error.
upsampler = VideoUpsampler(checkpoint_path=CKPT, upsampler_path=UPSAMPLER, dtype=torch.float32, device=cpu)
audio_decoder = AudioDecoder(checkpoint_path=CKPT, dtype=torch.float32, device=cpu)
# video VAE decode runs jit'd on jax (~100x the CPU decode); audio stays on CPU.
video_decoder = JittedVideoDecoder()

# --- stage-1 transformer resident on jax. Stage 2 (+distilled LoRA) is built later,
# after freeing stage 1, so only one ~38 GB transformer is resident at a time (full-res HBM). ---
print("building stage-1 transformer (jax)...")
with timed("build stage-1 transformer"):
    stage1_transformer = build_jitted_transformer()

stage1 = DiffusionStage(checkpoint_path=CKPT, dtype=DTYPE, device=jax_device)
stage2 = DiffusionStage(checkpoint_path=CKPT, dtype=DTYPE, device=jax_device)
scheduler = LTX2Scheduler()

# --- CPU: text encode + sigmas + noiser ---
images = [ImageConditioningInput(path=IMAGE, frame_idx=0, strength=IMAGE_STRENGTH)] if IMAGE is not None else []
with timed("gemma text encode (CPU)"):
    # ENHANCE_PROMPT defaults off, so the image/seed args are unused here
    # (they only feed the Gemma prompt-rewrite branch).
    ctx_p, ctx_n = prompt_encoder(
        [PROMPT, NEG],
        enhance_first_prompt=ENHANCE_PROMPT,
        enhance_prompt_image=images[0].path if images else None,
        enhance_prompt_seed=SEED,
    )

sigmas1_cpu = scheduler.execute(steps=STAGE1_STEPS).to(dtype=torch.float32, device=cpu)
generator = torch.Generator(device=cpu).manual_seed(SEED)
noiser = GaussianNoiser(generator=generator)

# --- move contexts CPU -> jax ---
v_context_p, a_context_p = to_jax(ctx_p.video_encoding), to_jax(ctx_p.audio_encoding)
v_context_n, a_context_n = to_jax(ctx_n.video_encoding), to_jax(ctx_n.audio_encoding)
sigmas1 = to_jax(sigmas1_cpu)

# half-resolution image conditioning for stage 1 (empty for t2v).
h1, w1 = H // 2, W // 2
stage1_conditionings = conditionings_to_jax(
    image_conditioner(
        lambda enc: combined_image_conditionings(
            images=images, height=h1, width=w1, video_encoder=enc, dtype=DTYPE, device=cpu
        )
    )
)

# Guider params from the checkpoint (LTX_2_3_PARAMS): cfg + rescale + modality + STG,
# matching the vanilla UNSET defaults. STG is on (stg_scale=1.0), handled by the
# per-perturbation jit routing in JittedX0Model.
params = detect_params(CKPT)
video_guider_factory = create_multimodal_guider_factory(params=params.video_guider_params, negative_context=v_context_n)
audio_guider_factory = create_multimodal_guider_factory(params=params.audio_guider_params, negative_context=a_context_n)

# --- stage 1: half-res CFG denoise on jax ---
print(f"stage 1: denoising {w1}x{h1} ({STAGE1_STEPS} steps) on jax...")
with timed("stage 1 denoise (compile + steps)"), env:
    v1, a1 = stage1.run(
        transformer=stage1_transformer,
        denoiser=FactoryGuidedDenoiser(
            v_context=v_context_p,
            a_context=a_context_p,
            video_guider_factory=video_guider_factory,
            audio_guider_factory=audio_guider_factory,
        ),
        sigmas=sigmas1,
        noiser=noiser,
        width=w1,
        height=h1,
        frames=FRAMES,
        fps=FPS,
        video=ModalitySpec(context=v_context_p, conditionings=stage1_conditionings),
        audio=ModalitySpec(context=a_context_p),
    )
    v1_latent_cpu = to_cpu(v1.latent[:1])

# --- spatial upsample on CPU, then back to jax ---
print("upsampling latent (CPU)...")
with timed("spatial upsample (CPU)"):
    upscaled_cpu = upsampler(v1_latent_cpu)
# back to bf16 (CPU upsampler ran in float32) for the bf16 stage-2 transformer.
upscaled = to_jax(upscaled_cpu.to(DTYPE))

# full-resolution image conditioning for stage 2 (empty for t2v)
stage2_conditionings = conditionings_to_jax(
    image_conditioner(
        lambda enc: combined_image_conditionings(
            images=images, height=H, width=W, video_encoder=enc, dtype=DTYPE, device=cpu
        )
    )
)

stage2_sigmas = to_jax(STAGE_2_DISTILLED_SIGMAS.to(dtype=torch.float32, device=cpu))
noise_scale = STAGE_2_DISTILLED_SIGMAS[0].item()

# free the stage-1 transformer before building stage 2 (bounds HBM at full res).
del stage1_transformer
gc.collect()
print("building stage-2 transformer with distilled LoRA (jax)...")
with timed("build stage-2 transformer (+distilled LoRA)"):
    stage2_transformer = build_jitted_transformer(
        loras=(LoraPathStrengthAndSDOps(DISTILLED_LORA, LORA_STRENGTH, LTXV_LORA_COMFY_RENAMING_MAP),)
    )

# --- stage 2: full-res distilled refine on jax (no CFG) ---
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
        video=ModalitySpec(
            context=v_context_p, conditionings=stage2_conditionings, noise_scale=noise_scale, initial_latent=upscaled
        ),
        audio=ModalitySpec(context=a_context_p, noise_scale=noise_scale, initial_latent=a1.latent),
    )
    a2_latent_cpu = to_cpu(a2.latent)
print("denoise done. video latent:", tuple(v2.latent.shape))

# --- video VAE decode jit'd on jax; audio decode on CPU ---
with timed("video decode (jit, jax)"), env:
    video_frames = video_decoder.decode_to_cpu(v2.latent)
with timed("audio decode + encode (CPU)"):
    audio = audio_decoder(a2_latent_cpu)
    encode_video(
        video=iter([video_frames]), fps=FPS, audio=audio, output_path="/tmp/out_two_stage.mp4", video_chunks_number=1
    )
print("wrote /tmp/out_two_stage.mp4")
