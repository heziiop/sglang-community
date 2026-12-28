"""Ascend MegaMoE inputs for GLM-5 replicated shared experts."""

from functools import lru_cache

import torch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_forward

_ARCH22_MIN_SHARED_INTERMEDIATE = 256
_ARCH22_SHARED_INTERMEDIATE_ALIGN = 128


def _prepare_arch22_shared_linear(
    linear: torch.nn.Module,
    *,
    expected_in: int,
    allow_bf16_nd: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, str] | None:
    """Return (weights, scales, kind) for one arch22 shared expert projection."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import _scale_to_uint64
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUW8A8Int8DynamicLinearMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if getattr(linear, "bias", None) is not None or getattr(linear, "tp_size", 1) != 1:
        return None
    weight = getattr(linear, "weight", None)
    # ModelSlim and compressed-tensors wrap the NPU kernel in a scheme.
    quant_method = getattr(
        getattr(linear, "scheme", None), "kernel", getattr(linear, "quant_method", None)
    )
    if weight is None or quant_method is None:
        return None

    if isinstance(quant_method, NPUW8A8Int8DynamicLinearMethod):
        # prepare_w8a8_int8_linear_weights already transposed to [in, out] FRACTAL_NZ.
        w = weight.data
        scale = getattr(linear, "weight_scale", None)
        if (
            w.dtype != torch.int8
            or w.ndim != 2
            or w.shape[0] != expected_in
            or scale is None
        ):
            return None
        scale_1d = scale.data.flatten().contiguous()
        if scale_1d.shape[0] != w.shape[1]:
            return None
        return [w], [_scale_to_uint64(scale_1d)], "int8"

    if isinstance(quant_method, UnquantizedLinearMethod):
        w = weight.data
        if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] != expected_in:
            return None
        w = w.transpose(0, 1).contiguous()
        if not allow_bf16_nd:
            from sgl_kernel_npu.operators.data_move import format_cast

            w = format_cast(w, int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ))
        return [w], None, "bf16"

    return None


def arch22_shared_expert_args(shared, config, *, routed_is_int8: bool) -> dict | None:
    """Build and cache arch22 MegaMoE shared expert kwargs, or None if ineligible."""
    gate_up = getattr(shared, "gate_up_proj", None)
    down = getattr(shared, "down_proj", None)
    if gate_up is None or down is None:
        return None

    sources = (
        getattr(gate_up, "weight", None),
        getattr(gate_up, "weight_scale", None),
        getattr(down, "weight", None),
        getattr(down, "weight_scale", None),
    )
    # Mixed INT8/BF16 down projection is valid only with W8A8 routing.
    if (
        sources[0] is not None
        and sources[0].dtype == torch.int8
        and sources[2] is not None
        and sources[2].dtype == torch.bfloat16
        and not routed_is_int8
    ):
        return None
    cached = getattr(shared, "_mega_moe_arch22_cache", None)
    if cached is not None and all(a is b for a, b in zip(sources, cached[0])):
        return cached[1]

    hidden = config.hidden_size
    w1_prepared = _prepare_arch22_shared_linear(
        gate_up, expected_in=hidden, allow_bf16_nd=False
    )
    if w1_prepared is None:
        shared._mega_moe_arch22_cache = (sources, None)
        return None
    w1_list, s1_list, w1_kind = w1_prepared
    shared_n = w1_list[0].shape[1]
    if (
        shared_n % 2 != 0
        or (shared_n // 2) < _ARCH22_MIN_SHARED_INTERMEDIATE
        or (shared_n // 2) % _ARCH22_SHARED_INTERMEDIATE_ALIGN != 0
    ):
        shared._mega_moe_arch22_cache = (sources, None)
        return None

    w2_prepared = _prepare_arch22_shared_linear(
        down,
        expected_in=shared_n // 2,
        allow_bf16_nd=(w1_kind == "int8" and routed_is_int8),
    )
    if w2_prepared is None:
        shared._mega_moe_arch22_cache = (sources, None)
        return None
    w2_list, s2_list, w2_kind = w2_prepared
    if w2_list[0].shape[1] != hidden or (
        w1_kind != w2_kind
        and not (w1_kind == "int8" and w2_kind == "bf16" and routed_is_int8)
    ):
        shared._mega_moe_arch22_cache = (sources, None)
        return None

    args = {
        "shared_l1_weights": w1_list,
        "shared_l2_weights": w2_list,
        "shared_l1_weights_sf": s1_list,
        "shared_l2_weights_sf": s2_list,
    }
    shared._mega_moe_arch22_cache = (sources, args)
    return args


@lru_cache(maxsize=1)
def _is_a3() -> bool:
    from torch_npu.npu._backends import get_soc_version

    return 250 <= get_soc_version() < 260


def try_mega_moe_forward(moe, hidden_states, forward_batch):
    """Arch22 (Atlas A2/A3) MegaMoE shared-expert fusion path (incl. draft)."""
    if (
        torch.compiler.is_compiling()
        or not envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.get()
    ):
        return None
    if getattr(moe.config, "model_type", None) not in ("glm_moe_dsa", "glm5_next_text"):
        return None
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if is_npu_arch35():
        return None
    shared = getattr(moe, "shared_experts", None)
    if (
        shared is None
        or not moe._shared_expert_tp1
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or getattr(moe, "is_hash", False)
        or getattr(moe, "_fuse_shared_experts_inside_sbo", False)
    ):
        return None

    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUUnquantMoEMethod,
        NPUW4A8Int8MoEMethod,
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    layer = moe.experts
    ops = layer.dispatcher.moe_ascend_ops_config
    is_prefill = get_is_extend_in_batch() or is_in_prefill_graph_scope()
    mode = ops.prefill if is_prefill else ops.decode
    if mode != "fused_op":
        return None

    arch22_kernels = (NPUUnquantMoEMethod, NPUW8A8Int8MoEMethod, NPUW4A8Int8MoEMethod)
    router = moe.topk.topk_config
    if (
        not isinstance(layer.w2_kernel, arch22_kernels)
        or type(layer.w13_kernel) is not type(layer.w2_kernel)
        or (not router.use_grouped_topk and router.correction_bias is None)
        or router.scoring_func != "sigmoid"
        or router.custom_routing_function is not None
        or router.num_shared_topk_slots
        or routing_simulation_enabled()
    ):
        return None

    config = layer.moe_runner_config
    shared_limit = getattr(shared, "swiglu_limit", None)
    if (
        config.activation != "silu"
        or config.gemm1_clamp_limit is not None
        or shared_limit != config.swiglu_limit
    ):
        return None

    # A2 only supports W4A8 routed + W8A8 shared. A3 also supports
    # W8A8 routing (including BF16 shared down) and all-BF16 experts.
    kernel = layer.w2_kernel
    if not isinstance(kernel, NPUW4A8Int8MoEMethod) and not _is_a3():
        return None
    gate_up = getattr(shared, "gate_up_proj", None)
    weight = getattr(gate_up, "weight", None)
    expected_dtype = (
        torch.bfloat16 if isinstance(kernel, NPUUnquantMoEMethod) else torch.int8
    )
    if weight is None or weight.dtype != expected_dtype:
        return None
    if expected_dtype == torch.int8 and envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
        return None
    args = arch22_shared_expert_args(
        shared, config, routed_is_int8=isinstance(kernel, NPUW8A8Int8MoEMethod)
    )
    if args is None:
        return None
    # Keep CP physical rows through dispatch. TopK and every MegaMoE chunk
    # use the same rank-local valid prefix from the forward context.
    with get_forward().scoped(npu_mega_moe_shared_args=args):
        if hidden_states.shape[0]:
            logits = moe.gate(hidden_states, forward_batch=forward_batch)
            topk = moe.topk(hidden_states, logits)
        else:
            topk = moe.topk.empty_topk_output(hidden_states.device)
        return moe.experts(hidden_states=hidden_states, topk_output=topk)
