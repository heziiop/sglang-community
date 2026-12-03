"""Ascend 950 block-128 activation quantization for block-32 MX GEMMs."""

import torch


def npu_mxfp8_quantize_block128(
    input: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 ``[M, K]``, with ``K`` a positive multiple of 128.

    Returns E4M3 activations and raw E8M0 scales in ``[M, K/64, 2]`` layout.
    Each block-128 scale is repeated four times, so block-32 MX GEMMs use the
    same scale for all 128 values. Supports zero rows and noncontiguous input.
    """
    if input.ndim != 2 or input.shape[1] == 0 or input.shape[1] % 128:
        raise ValueError(
            "block-128 MXFP8 requires [M, K] with positive K divisible by 128"
        )
    if input.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("block-128 MXFP8 requires BF16 or FP16 input")

    rows, cols = input.shape
    if rows == 0:
        return (
            torch.empty_like(input, dtype=torch.float8_e4m3fn),
            torch.empty((rows, cols // 64, 2), device=input.device, dtype=torch.uint8),
        )

    quantized, scale = torch.ops.npu.npu_dynamic_mx_quant(
        input, dst_type=torch.float8_e4m3fn, block_size=128
    )
    # CANN pairs the scales, padding an odd number of blocks with one byte.
    # Remove that padding before expanding, and copy bytes rather than E8M0 values.
    scale = scale.view(torch.uint8).reshape(rows, -1)[:, : cols // 128]
    scale = scale.repeat_interleave(4, dim=1).reshape(rows, cols // 64, 2)
    return quantized, scale
