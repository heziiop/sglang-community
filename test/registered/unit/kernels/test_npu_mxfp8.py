"""Block-128 to block-32 MX scale layout tests; no NPU is required."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.npu_mxfp8 import npu_mxfp8_quantize_block128
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuMxfp8Block128(CustomTestCase):
    def test_expanded_scales_preserve_block128_dequantization(self):
        # Native scales are paired, with padding for odd block counts. Padding
        # must not become a scale for the next row, and each scale must cover
        # four consecutive 32-element groups rather than four separate tiles.
        rows = 3
        for cols in (128, 256, 384):
            for scale_dtype in (torch.uint8, torch.float8_e8m0fnu):
                with self.subTest(cols=cols, scale_dtype=scale_dtype):
                    input = torch.zeros(cols, rows, dtype=torch.bfloat16).t()
                    quantized = torch.ones(rows, cols, dtype=torch.float8_e4m3fn)
                    blocks = cols // 128
                    exponents = torch.arange(rows * blocks).reshape(rows, blocks)
                    native_scale = torch.full(
                        (rows, (blocks + 1) // 2 * 2), 255, dtype=torch.uint8
                    )
                    native_scale[:, :blocks] = (exponents + 120).to(torch.uint8)
                    native_scale = native_scale.reshape(rows, -1, 2).view(scale_dtype)
                    with patch.object(
                        torch.ops.npu,
                        "npu_dynamic_mx_quant",
                        return_value=(quantized, native_scale),
                        create=True,
                    ) as quantize:
                        actual_q, actual_scale = npu_mxfp8_quantize_block128(input)

                    self.assertEqual(quantize.call_args.kwargs["block_size"], 128)
                    self.assertEqual(
                        quantize.call_args.kwargs["dst_type"], torch.float8_e4m3fn
                    )
                    self.assertEqual(actual_scale.shape, (rows, cols // 64, 2))
                    self.assertEqual(actual_scale.dtype, torch.uint8)
                    self.assertTrue(actual_scale.is_contiguous())
                    actual = actual_q.float().reshape(rows, cols // 32, 32)
                    actual = actual * torch.exp2(
                        actual_scale.reshape(rows, cols // 32).float() - 127
                    ).unsqueeze(-1)
                    expected = quantized.float().reshape(rows, blocks, 128)
                    expected = expected * torch.exp2(exponents.float() - 7).unsqueeze(
                        -1
                    )
                    torch.testing.assert_close(
                        actual.reshape(rows, cols), expected.reshape(rows, cols)
                    )

    def test_empty_dispatch_does_not_launch_quantization(self):
        with patch.object(
            torch.ops.npu,
            "npu_dynamic_mx_quant",
            side_effect=AssertionError("empty input must not launch the NPU op"),
            create=True,
        ):
            quantized, scale = npu_mxfp8_quantize_block128(
                torch.empty(0, 384, dtype=torch.bfloat16)
            )
        self.assertEqual(quantized.shape, (0, 384))
        self.assertEqual(quantized.dtype, torch.float8_e4m3fn)
        self.assertEqual(scale.shape, (0, 6, 2))
        self.assertEqual(scale.dtype, torch.uint8)

    def test_rejects_inputs_without_a_valid_block128_layout(self):
        for shape, dtype in (
            ((128,), torch.bfloat16),
            ((2, 64), torch.bfloat16),
            ((2, 0), torch.bfloat16),
            ((2, 128), torch.float32),
        ):
            with self.subTest(shape=shape, dtype=dtype):
                with self.assertRaises(ValueError):
                    npu_mxfp8_quantize_block128(torch.empty(shape, dtype=dtype))


if __name__ == "__main__":
    unittest.main()
