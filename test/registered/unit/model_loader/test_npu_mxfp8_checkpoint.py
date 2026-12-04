"""Byte preservation when loading serialized MXFP8 on the Ascend path."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import get_quant_config
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_QUANT_MODULE = "sglang.srt.layers.quantization.fp8"
_NPU_QUANT_MODULE = "sglang.srt.hardware_backend.npu.quantization"
_LOADER_MODULE = "sglang.srt.model_loader.loader"


class _DeepseekModel(DeepseekV2WeightLoaderMixin, torch.nn.Module):
    load_weights = DeepseekV2WeightLoaderMixin.do_load_weights

    def __init__(self, config):
        super().__init__()
        self.quant_config = config
        self.config = SimpleNamespace(n_routed_experts=1)
        self.num_fused_shared_experts = 0
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])


class _MoEModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.quant_config = config
        experts = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(experts)
        experts.quant_config = config
        experts.quant_method = config.get_quant_method(experts, "experts")
        experts.weight_load_method = None
        experts.use_flashinfer_trtllm_moe = False
        experts._has_fused_shared = False
        experts.use_padded_loading = False
        experts.use_presharded_weights = False
        experts.moe_tp_size = 2
        experts.moe_tp_rank = 1
        experts.moe_runner_config = MoeRunnerConfig(is_gated=True)
        experts.quant_method.create_weights(
            experts,
            1,
            64,
            64,
            torch.bfloat16,
            weight_loader=experts._weight_loader_impl,
        )
        experts.quant_method.create_moe_runner(experts, experts.moe_runner_config)
        self.experts = experts

    def load_weights(self, weights):
        for name, tensor in weights:
            shard, suffix = name.split(".")
            prefix = "w2" if shard == "w2" else "w13"
            param_name = f"{prefix}_{suffix}"
            param = getattr(self.experts, param_name)
            param.weight_loader(param, tensor, param_name, shard, 0)


class TestNPUMXFP8Checkpoint(CustomTestCase):
    def setUp(self):
        for target in (
            f"{_QUANT_MODULE}.is_npu",
            f"{_NPU_QUANT_MODULE}.linear_method_npu.is_npu_arch35",
            f"{_NPU_QUANT_MODULE}.mxfp8_moe.is_npu_arch35",
            f"{_LOADER_MODULE}.is_npu",
        ):
            patcher = patch(target, return_value=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.config = Fp8Config.from_config({"quant_method": "mxfp8"})

    def test_modelopt_sidecar_selects_serialized_loading(self):
        with tempfile.TemporaryDirectory() as path:
            model_config = ModelConfig.__new__(ModelConfig)
            model_config.quantization = "mxfp8"
            model_config.hf_config = PretrainedConfig()
            model_config.model_path = path
            sidecar = Path(path, "hf_quant_config.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "quantization": {
                            "quant_algo": "MXFP8",
                            "exclude_modules": ["lm_head"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            config = get_quant_config(model_config, LoadConfig(), {})
            self.assertTrue(config.is_checkpoint_fp8_serialized)
            self.assertIn("lm_head", config.ignored_layers)
            sidecar.unlink()
            online_config = get_quant_config(model_config, LoadConfig(), {})
            self.assertFalse(online_config.is_checkpoint_fp8_serialized)

    def test_dense_tp_load_preserves_e8m0_bytes_and_pads_odd_scale_count(self):
        model = _DeepseekModel(self.config)
        attn = model.model.layers[0].self_attn = torch.nn.Module()
        with patch(
            "sglang.srt.layers.linear._resolve_linear_group",
            return_value=SimpleNamespace(rank_in_group=1, world_size=2),
        ):
            proj = RowParallelLinear(
                64, 3, bias=False, params_dtype=torch.bfloat16, quant_config=self.config
            )
        attn.o_proj = proj
        weight = (torch.arange(192).reshape(3, 64) % 23 - 11).to(torch.float8_e4m3fn)
        scale_bytes = torch.tensor(
            [[125, 126], [127, 128], [129, 130]], dtype=torch.uint8
        )
        checkpoint = [
            ("model.layers.0.self_attn.o_proj.weight", weight),
            (
                "model.layers.0.self_attn.o_proj.weight_scale",
                scale_bytes.view(torch.float8_e8m0fnu),
            ),
        ]
        DefaultModelLoader.load_weights_and_postprocess(
            model, iter(checkpoint), torch.device("cpu")
        )
        torch.testing.assert_close(
            proj.weight.T.view(torch.uint8), weight[:, 32:].view(torch.uint8)
        )
        torch.testing.assert_close(proj.weight_scale_inv[0, :, 0], scale_bytes[:, 1])
        self.assertEqual(torch.count_nonzero(proj.weight_scale_inv[0, :, 1]), 0)

    def test_mla_splits_bf16_weights_before_mxfp8_linear_relayout(self):
        proj = ReplicatedLinear(
            96, 8, bias=False, quant_config=self.config, prefix="self_attn.kv_b_proj"
        )
        weight = ((torch.arange(768).reshape(8, 96) % 31) - 15).to(torch.float8_e4m3fn)
        scale = torch.arange(116, 140, dtype=torch.uint8).reshape(8, 3)
        scale[0, 0] = 0  # A valid UE8M0 scale, not a missing group.
        proj.weight.weight_loader(proj.weight, weight)
        attn = SimpleNamespace(
            kv_b_proj=proj, qk_nope_head_dim=3, v_head_dim=1, w_kc=None, w_vc=None
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
            ),
            quant_config=self.config,
        )
        with patch(
            "sglang.srt.models.deepseek_common.deepseek_weight_loader._is_npu", True
        ):
            with self.assertRaisesRegex(
                ValueError, "self_attn.kv_b_proj.weight_scale_inv"
            ):
                DeepseekV2WeightLoaderMixin.post_load_weights(model)
            with self.assertRaisesRegex(
                ValueError, "expected a matrix with 3 scale columns"
            ):
                proj.weight_scale_inv.weight_loader(proj.weight_scale_inv, scale[:, :1])
            proj.weight_scale_inv.weight_loader(
                proj.weight_scale_inv, scale.view(torch.float8_e8m0fnu)
            )
            DeepseekV2WeightLoaderMixin.post_load_weights(model)

        dense = (
            weight.float()
            * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
        ).bfloat16()
        dense = dense.reshape(2, 4, 96)
        torch.testing.assert_close(attn.w_kc, dense[:, :3], rtol=0, atol=0)
        torch.testing.assert_close(
            attn.w_vc, dense[:, 3:].transpose(1, 2), rtol=0, atol=0
        )
        proj.quant_method.process_weights_after_loading(proj)
        torch.testing.assert_close(
            proj.weight.T.view(torch.uint8), weight.view(torch.uint8)
        )
        packed_scale = torch.nn.functional.pad(scale, (0, 1)).reshape(8, 2, 2)
        torch.testing.assert_close(proj.weight_scale_inv, packed_scale.transpose(0, 1))

        # A later MLA post-load can see weights already laid out for NPU matmul.
        weight_ptr = proj.weight.data_ptr()
        scale_ptr = proj.weight_scale_inv.data_ptr()
        with patch(
            "sglang.srt.models.deepseek_common.deepseek_weight_loader._is_npu", True
        ):
            attn.w_kc = None
            attn.w_vc = None
            DeepseekV2WeightLoaderMixin.post_load_weights(model)
            DeepseekV2WeightLoaderMixin.post_load_weights(model)

        torch.testing.assert_close(attn.w_kc, dense[:, :3], rtol=0, atol=0)
        torch.testing.assert_close(
            attn.w_vc, dense[:, 3:].transpose(1, 2), rtol=0, atol=0
        )
        self.assertEqual(proj.weight.data_ptr(), weight_ptr)
        self.assertEqual(proj.weight_scale_inv.data_ptr(), scale_ptr)
        torch.testing.assert_close(
            proj.weight.T.view(torch.uint8), weight.view(torch.uint8)
        )
        torch.testing.assert_close(proj.weight_scale_inv, packed_scale.transpose(0, 1))

    def test_unaligned_row_tp_is_rejected_even_if_generic_check_is_skipped(self):
        with (
            patch(
                "sglang.srt.layers.linear._resolve_linear_group",
                return_value=SimpleNamespace(rank_in_group=1, world_size=2),
            ),
            self.assertRaisesRegex(ValueError, "test.proj.*divisible by 32"),
        ):
            RowParallelLinear(
                96,
                64,
                bias=False,
                prefix="test.proj",
                quant_config=self.config,
                skip_block_quant_check=True,
            )

    def test_quantized_lm_head_fails_during_checkpoint_loading(self):
        model = _DeepseekModel(self.config)
        with self.assertRaisesRegex(ValueError, "checkpoint contains lm_head.weight"):
            DefaultModelLoader.load_weights_only(
                model,
                iter(
                    [("lm_head.weight", torch.zeros(8, 32, dtype=torch.float8_e4m3fn))]
                ),
                torch.device("cpu"),
            )

    def test_deepseek_mxfp8_rejects_quantized_router_and_indexer_weights_proj(self):
        """E4M3 payloads for dense router and indexer parameters must fail to load."""

        model = _DeepseekModel(self.config)
        layer = model.model.layers[0]
        layer.mlp = torch.nn.Module()
        layer.mlp.gate = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
        layer.self_attn = torch.nn.Module()
        layer.self_attn.indexer = torch.nn.Module()
        layer.self_attn.indexer.weights_proj = torch.nn.Linear(
            32, 2, bias=False, dtype=torch.bfloat16
        )
        dense_weight = torch.full((2, 32), 2.0, dtype=torch.bfloat16)
        payload = torch.ones((2, 32), dtype=torch.float8_e4m3fn)
        scale = torch.full((2, 1), 128, dtype=torch.uint8)
        with patch(
            "sglang.srt.models.deepseek_common.deepseek_weight_loader._is_npu", True
        ):
            for module in ("mlp.gate", "self_attn.indexer.weights_proj"):
                prefix = f"model.layers.0.{module}"
                for suffix, tensor in (("weight", payload), ("weight_scale", scale)):
                    with (
                        self.subTest(module=module, suffix=suffix),
                        self.assertRaisesRegex(ValueError, "requires unquantized"),
                    ):
                        DefaultModelLoader.load_weights_only(
                            model, [(f"{prefix}.{suffix}", tensor)], torch.device("cpu")
                        )
                DefaultModelLoader.load_weights_only(
                    model, [(f"{prefix}.weight", dense_weight)], torch.device("cpu")
                )
                torch.testing.assert_close(
                    model.get_submodule(prefix).weight, dense_weight
                )

    def test_moe_rejects_incompatible_a2a_configuration(self):
        """Reject wire formats and backends that cannot run the checkpoint GMMs."""
        cases = (
            (MoeA2ABackend.ASCEND_FUSEEP, "auto", "--moe-a2a-backend ascend_fuseep"),
            (MoeA2ABackend.DEEPEP, "fp8", "--deepep-dispatcher-output-dtype"),
            (MoeA2ABackend.DEEPEP, "int8", "--deepep-dispatcher-output-dtype"),
            (MoeA2ABackend.DEEPEP, "nvfp4", "--deepep-dispatcher-output-dtype"),
            (MoeA2ABackend.DEEPEP, "auto", None),
            (MoeA2ABackend.DEEPEP, "bf16", None),
        )
        for backend, dtype, error in cases:
            with (
                self.subTest(backend=backend, dtype=dtype),
                get_context().override_server_args(
                    model_path="dummy", deepep_dispatcher_output_dtype=dtype
                ),
                get_flags().moe.override(a2a_backend=backend),
                patch("sglang.srt.layers.moe.moe_runner.runner.MoeRunner"),
            ):
                if error is None:
                    _MoEModel(self.config)
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        _MoEModel(self.config)

    def test_moe_tp_load_preserves_gate_up_order_and_down_scale_shard(self):
        with patch("sglang.srt.layers.moe.moe_runner.runner.MoeRunner"):
            model = _MoEModel(self.config)
        gate = torch.ones(128, 64).to(torch.float8_e4m3fn)
        up = torch.full((128, 64), 2.0).to(torch.float8_e4m3fn)
        down = (torch.arange(128).expand(64, -1) % 23).to(torch.float8_e4m3fn)
        gate_scale = torch.full((128, 2), 126, dtype=torch.uint8)
        up_scale = torch.full((128, 2), 128, dtype=torch.uint8)
        down_scale = torch.tensor([124, 125, 126, 127], dtype=torch.uint8).expand(
            64, -1
        )
        checkpoint = [
            ("w1.weight", gate),
            ("w3.weight", up),
            ("w2.weight", down),
            ("w1.weight_scale", gate_scale),
            ("w3.weight_scale_inv", up_scale.view(torch.float8_e8m0fnu)),
            ("w2.weight_scale_inv", down_scale.view(torch.float8_e8m0fnu)),
        ]
        with self.assertRaisesRegex(ValueError, "experts.w13_weight_scale_inv"):
            DefaultModelLoader.load_weights_and_postprocess(
                model,
                (weight for weight in checkpoint if weight[0] != "w3.weight_scale_inv"),
                torch.device("cpu"),
            )
        experts = model.experts
        with self.assertRaisesRegex(ValueError, "w2_weight_scale_inv.*expected"):
            model.load_weights([("w2.weight_scale_inv", down_scale[:, :2])])
        DefaultModelLoader.load_weights_and_postprocess(
            model, iter(checkpoint), torch.device("cpu")
        )
        torch.testing.assert_close(
            experts.w13_weight[0].T.view(torch.uint8),
            torch.cat((gate[64:].view(torch.uint8), up[64:].view(torch.uint8))),
        )
        torch.testing.assert_close(
            experts.w13_weight_scale_inv[0, 0],
            torch.cat((gate_scale[64:], up_scale[64:])),
        )
        torch.testing.assert_close(
            experts.w2_weight[0].T.view(torch.uint8), down[:, 64:].view(torch.uint8)
        )
        torch.testing.assert_close(experts.w2_weight_scale_inv[0, 0], down_scale[:, 2:])


if __name__ == "__main__":
    unittest.main()
