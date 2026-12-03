"""Ascend execution for serialized E4M3/UE8M0 MoE checkpoints."""

import torch

from sglang.srt.hardware_backend.npu.quantization.linear_utils import (
    MXFP8_INVALID_SCALE,
    mxfp8_checkpoint_weight_loader,
    validate_mxfp8_checkpoint_scale,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUMXFP8MoEMethod
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    build_ascend_quant_info,
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.utils import (
    NPUACLFormat,
    is_npu_arch35,
    npu_format_cast,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.runtime_context import get_exec


class NPUMXFP8FusedMoEMethod(Fp8MoEMethod):
    """Load checkpoint-format expert shards and reuse the native MXFP8 GMMs."""

    def __init__(self, quant_config, prefix: str = ""):
        if not is_npu_arch35():
            raise ValueError("Serialized MXFP8 weights require Ascend 950.")
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            raise ValueError(
                "MXFP8 MoE on Ascend requires --moe-runner-backend auto "
                f"or ascend, got {backend.value!r}."
            )
        a2a_backend = get_moe_a2a_backend()
        if a2a_backend.is_ascend_fuseep():
            raise ValueError(
                "Ascend MXFP8 checkpoint MoE does not support "
                "--moe-a2a-backend ascend_fuseep. Use deepep for expert parallelism."
            )
        if a2a_backend.is_deepep():
            dispatcher_dtype = get_exec().moe.deepep_dispatcher_output_dtype
            if dispatcher_dtype not in ("auto", "bf16"):
                raise ValueError(
                    "Ascend MXFP8 checkpoint MoE requires "
                    "--deepep-dispatcher-output-dtype auto or bf16, "
                    f"got {dispatcher_dtype!r}."
                )
        super().__init__(quant_config)
        self.prefix = prefix

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        with_bias=False,
        **extra_weight_attrs,
    ):
        if with_bias:
            raise ValueError("Ascend MXFP8 MoE does not support expert bias.")
        if hidden_size % 64 or intermediate_size_per_partition % 64:
            raise ValueError(
                f"Ascend MXFP8 MoE layer {self.prefix} requires hidden size and "
                "TP-local expert intermediate size divisible by 64, got "
                f"{hidden_size} and {intermediate_size_per_partition}."
            )
        weight_loader = extra_weight_attrs["weight_loader"]

        def load_shard(param, loaded_weight, weight_name, shard_id, *args, **kwargs):
            # The generic MoE loader accepts short shards for padded layouts.
            # Here every checkpoint group must have exactly one destination.
            expected = list(param.shape[-2:])
            if shard_id in ("w1", "w3") and layer.moe_runner_config.is_gated:
                expected[0] //= 2
            if not layer.use_presharded_weights:
                expected[1 if shard_id == "w2" else 0] *= layer.moe_tp_size
            if loaded_weight.shape[-2:] != tuple(expected):
                raise ValueError(
                    f"Invalid MXFP8 checkpoint shape for {weight_name} ({shard_id}): "
                    f"expected trailing dimensions {tuple(expected)}, "
                    f"got {tuple(loaded_weight.shape)}."
                )
            return weight_loader(
                param, loaded_weight, weight_name, shard_id, *args, **kwargs
            )

        extra_weight_attrs["weight_loader"] = mxfp8_checkpoint_weight_loader(
            load_shard, self.prefix
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
            scale.data.fill_(MXFP8_INVALID_SCALE)

    def create_moe_runner(self, layer, moe_runner_config):
        self.moe_runner_config = moe_runner_config
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=NPUMXFP8MoEMethod("w13"),
            w2_kernel=NPUMXFP8MoEMethod("w2"),
        )
        self._owns_moe_runner = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for prefix in ("w13", "w2"):
            name = f"{prefix}_weight_scale_inv"
            validate_mxfp8_checkpoint_scale(
                getattr(layer, name), f"{self.prefix}.{name}"
            )
        for prefix in ("w13", "w2"):
            getattr(layer, f"{prefix}_kernel").process_weights_after_loading(
                layer, prefix, scale_suffix="weight_scale_inv"
            )

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        for prefix in ("w13", "w2"):
            scale = getattr(layer, f"{prefix}_weight_scale_inv")
            if scale.ndim != 4:
                continue
            weight = getattr(layer, f"{prefix}_weight")
            weight.data = npu_format_cast(
                weight.data.transpose(1, 2), NPUACLFormat.ACL_FORMAT_ND
            )
            scale.data = scale.data.transpose(1, 2).flatten(2)

    def apply(self, layer, dispatch_output):
        return self.runner.run(dispatch_output, build_ascend_quant_info(layer))
