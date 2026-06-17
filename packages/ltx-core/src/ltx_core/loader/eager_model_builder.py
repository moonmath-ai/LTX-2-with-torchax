"""Eager, resident model builder for the torchax/JAX (TPU) path.

``SingleGPUModelBuilder`` is shaped for small-memory GPUs: it builds on the meta
device and hands a CPU/CUDA model back to ``gpu_model()``, which evicts it
(``.to("meta")``) right after use. The TPU paradigm is the opposite: HBM is large
(a v7 ``tpu7x`` chip is 192 GB), so we load the weights **once**, place them
resident on the JAX device, and keep them there to jit and reuse across prompts.

This builder produces that resident model. The earlier bring-up workaround built
the full model in CPU torch and then moved the whole module with ``model.to("jax")``
-- transiently holding two copies of every weight (CPU + device). Here we instead
resolve the fused state dict on CPU and stream it tensor-by-tensor onto the JAX
device via ``torchax``, dropping each CPU tensor as it lands, then assign the JAX
tensors into the meta model in one ``load_state_dict``. The CPU-side load and LoRA
fusion are the same math as ``SingleGPUModelBuilder`` (LoRA fusion already runs on
CPU when no CUDA is present), so results match the proven path.
"""

import logging
from dataclasses import dataclass, field, replace
from typing import Generic

import torch
import torchax

from ltx_core.loader.fuse_loras import FuseRule, apply_loras, bf16_fuse_rule
from ltx_core.loader.helpers import create_meta_model, load_state_dict, read_model_config
from ltx_core.loader.module_ops import ModuleOps
from ltx_core.loader.primitives import (
    LoRAAdaptableProtocol,
    LoraPathStrengthAndSDOps,
    LoraStateDictWithStrength,
    ModelBuilderProtocol,
    StateDict,
    StateDictLoader,
)
from ltx_core.loader.registry import DummyRegistry, Registry
from ltx_core.loader.sd_ops import SDOps
from ltx_core.loader.sft_loader import SafetensorsModelStateDictLoader
from ltx_core.loader.single_gpu_model_builder import _check_uninitialized
from ltx_core.model.model_protocol import ModelConfigurator, ModelType

logger: logging.Logger = logging.getLogger(__name__)


def _resolve_cpu_state_dict(
    model_path: str | tuple[str, ...],
    loras: tuple[LoraPathStrengthAndSDOps, ...],
    loader: StateDictLoader,
    registry: Registry,
    dtype: torch.dtype | None,
    model_sd_ops: SDOps | None,
    lora_load_device: torch.device,
    fuse_rule: FuseRule,
) -> dict[str, torch.Tensor]:
    """Return the fully fused, dtype-cast state dict on CPU, ready to place on device.

    Mirrors ``single_gpu_model_builder._load_model_weights`` up to (but not
    including) loading into the model: base weights are read on CPU, LoRA deltas
    are fused in, and an optional dtype cast is applied. Kept separate from the
    device placement so the TPU path can stream tensors onto the JAX device.
    """
    cpu = torch.device("cpu")
    model_sd = load_state_dict(model_path, loader, registry, cpu, model_sd_ops)

    strengths = [lora.strength for lora in loras]
    if not strengths or (min(strengths) == 0 and max(strengths) == 0):
        sd = model_sd.sd
    else:
        lora_state_dicts = [
            load_state_dict([lora.path], loader, registry, lora_load_device, lora.sd_ops) for lora in loras
        ]
        pairs = [
            LoraStateDictWithStrength(lsd, strength) for lsd, strength in zip(lora_state_dicts, strengths, strict=True)
        ]
        fused = apply_loras(
            model_sd=model_sd,
            lora_sd_and_strengths=pairs,
            fuse_rule=fuse_rule,
            destination_sd=model_sd if isinstance(registry, DummyRegistry) else None,
        )
        sd = fused.sd

    if dtype is not None:
        sd = {key: value.to(dtype=dtype) for key, value in sd.items()}
    return sd


@dataclass(frozen=True)
class EagerModelBuilder(Generic[ModelType], ModelBuilderProtocol[ModelType], LoRAAdaptableProtocol):
    """Build a resident model with weights placed on the JAX device via torchax.

    Construction surface matches :class:`SingleGPUModelBuilder` so the two are
    interchangeable wherever a :class:`ModelBuilderProtocol` is expected. The
    difference is ``build()``: it places weights once on the JAX device and
    returns them resident (no ``.to("meta")`` eviction), which is what the
    load-once/jit/reuse TPU flow needs.

    Sharding across the v7's two cores (JAX/GSPMD) is a future extension -- a
    single core's ~102 GB already holds the 22B model -- so for now every weight
    lands on the default JAX device.
    """

    model_class_configurator: type[ModelConfigurator[ModelType]]
    model_path: str | tuple[str, ...]
    model_sd_ops: SDOps | None = None
    module_ops: tuple[ModuleOps, ...] = field(default_factory=tuple)
    loras: tuple[LoraPathStrengthAndSDOps, ...] = field(default_factory=tuple)
    model_loader: StateDictLoader = field(default_factory=SafetensorsModelStateDictLoader)
    registry: Registry = field(default_factory=DummyRegistry)
    lora_load_device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    fuse_rule: FuseRule = bf16_fuse_rule

    def lora(self, lora_path: str, strength: float, sd_ops: SDOps) -> "EagerModelBuilder":
        return replace(self, loras=(*self.loras, LoraPathStrengthAndSDOps(lora_path, strength, sd_ops)))

    def with_sd_ops(self, sd_ops: SDOps | None) -> "EagerModelBuilder":
        return replace(self, model_sd_ops=sd_ops)

    def with_module_ops(self, module_ops: tuple[ModuleOps, ...]) -> "EagerModelBuilder":
        return replace(self, module_ops=module_ops)

    def with_loras(self, loras: tuple[LoraPathStrengthAndSDOps, ...]) -> "EagerModelBuilder":
        return replace(self, loras=loras)

    def with_registry(self, registry: Registry) -> "EagerModelBuilder":
        return replace(self, registry=registry)

    def with_lora_load_device(self, device: torch.device) -> "EagerModelBuilder":
        return replace(self, lora_load_device=device)

    def with_fuse_rule(self, fuse_rule: FuseRule) -> "EagerModelBuilder":
        return replace(self, fuse_rule=fuse_rule)

    def model_config(self) -> dict:
        return read_model_config(self.model_path, self.model_loader)

    def meta_model(self, config: dict, module_ops: tuple[ModuleOps, ...]) -> ModelType:
        return create_meta_model(self.model_class_configurator, config, module_ops)

    def load_sd(
        self, paths: list[str], registry: Registry, device: torch.device | None, sd_ops: SDOps | None = None
    ) -> StateDict:
        return load_state_dict(paths, self.model_loader, registry, device, sd_ops)

    def build(
        self,
        device: torch.device | None = None,  # noqa: ARG002 -- placement is on the JAX device; see class docstring
        dtype: torch.dtype | None = None,
        **kwargs: object,  # noqa: ARG002
    ) -> ModelType:
        # Build the meta model and resolve the fused CPU state dict with torchax
        # modes OFF: these are plain CPU torch + safetensors ops, and if torchax
        # is globally enabled it intercepts the safetensors `.to(cpu)` and the
        # meta-device module construction (ValueError on UntypedStorage).
        # disable_temporarily() is a no-op when torchax is not enabled, so this is
        # safe whether or not the caller has called enable_globally().
        with torchax.disable_temporarily():
            config = self.model_config()
            meta_model = self.meta_model(config, self.module_ops)
            cpu_sd = _resolve_cpu_state_dict(
                model_path=self.model_path,
                loras=self.loras,
                loader=self.model_loader,
                registry=self.registry,
                dtype=dtype,
                model_sd_ops=self.model_sd_ops,
                lora_load_device=self.lora_load_device,
                fuse_rule=self.fuse_rule,
            )

        # Stream each weight onto the JAX device, dropping the CPU tensor as it
        # lands so host RAM never holds the whole model twice. to_xla() does not
        # require torchax to be globally enabled.
        env = torchax.default_env()
        jax_sd: dict[str, torch.Tensor] = {}
        for key in list(cpu_sd):
            jax_sd[key] = env.to_xla(cpu_sd.pop(key))

        meta_model.load_state_dict(jax_sd, strict=False, assign=True)

        uninitialized = _check_uninitialized(meta_model)
        if uninitialized:
            logger.warning(f"Uninitialized parameters or buffers: {uninitialized}")
        return meta_model
