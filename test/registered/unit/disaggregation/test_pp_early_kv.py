from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation import prefill
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def case():
    scheduler = prefill.SchedulerDisaggregationPrefillMixin()
    scheduler.disable_radix_cache = True
    scheduler.enable_staging = False
    scheduler.kv_checksum_computer = None
    scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        transfer_backend=prefill.TransferBackend.ASCEND
    )
    scheduler.disagg_metadata_buffers = Mock()
    scheduler.send_kv_chunk = Mock()
    scheduler._send_kv_chunk = Mock()
    parallel = SimpleNamespace(
        pp_size=2,
        pp_rank=1,
        pp_async_batch_depth=0,
        attn_tp_size=1,
        attn_cp_rank=0,
        enable_cp_tp_group_sharing=False,
        enable_dsa_cache_layer_split=False,
    )
    mgr = Mock(spec=prefill.CommonKVManager)
    mgr.is_dummy_cp_rank = False
    mgr.kv_shard_size = 1
    mgr.deferred_bootstrap = None
    mgr.kv_args = SimpleNamespace(state_types=[prefill.StateType.DSA])
    mgr.request_status = {37: prefill.KVPoll.WaitingForInput}
    req = Req("pp-early-kv", "", [1, 2], SamplingParams())
    req.disagg_kv_sender = SimpleNamespace(kv_mgr=mgr)
    req.bootstrap_host = "localhost"
    req.bootstrap_room = 37
    req.metadata_buffer_index = 3
    req.extend_end = 2
    batch = SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        forward_mode=SimpleNamespace(is_extend=lambda: True),
    )
    draft = SimpleNamespace(
        topk_p=torch.tensor([[0.7]]),
        topk_index=torch.tensor([[9]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
        dsa_topk_indices=torch.tensor([[1, 0]]),
    )
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([7]),
        next_draft_input=draft,
    )
    with (
        patch.object(prefill, "_is_npu", True),
        patch.object(prefill, "get_parallel", return_value=parallel),
        envs.SGLANG_PD_PP2_EARLY_KV.override(True),
    ):
        yield scheduler, parallel, mgr, req, batch, result, Mock()


@pytest.mark.parametrize("cp_rank", [0, 3])
def test_tail_submits_once_and_waits_for_mtp(case, cp_rank):
    s, p, mgr, req, batch, result, event = case
    p.attn_cp_rank = cp_rank
    mgr.enable_all_cp_ranks_for_transfer = cp_rank != 0

    def submit(original, *, last_chunk, metadata_ready):
        event.synchronize.assert_called_once_with()
        s.disagg_metadata_buffers.set_buf.assert_called_once()
        assert original is req and last_chunk and metadata_ready
        req.start_send_idx = 2

    s._send_kv_chunk.side_effect = submit
    s.maybe_enqueue_tail_kv(batch, result, event)
    s.maybe_enqueue_tail_kv(batch, result, event)
    s._send_kv_chunk.assert_called_once()
    view = s.disagg_metadata_buffers.set_buf.call_args.args[0]
    assert view is not req and not req.output_ids and list(view.output_ids) == [7]
    assert view.metadata_buffer_index == 3
    assert view.output_topk_index.tolist() == [9]
    assert view.hidden_states_tensor.tolist() == [1, 2]
    assert view.output_dsa_topk_indices.tolist() == [1, 0]
    s._finish_prefill_kv_send(req, 7)
    assert not hasattr(req, "_pd_tail_send")
    s.send_kv_chunk.assert_not_called()


@pytest.mark.parametrize(
    "reason", ["off", "dummy", "pending", "chunked", "abort", "async", "no_mtp"]
)
def test_ineligible_request_does_not_publish(case, reason):
    s, p, mgr, req, batch, result, event = case
    if reason == "dummy":
        mgr.is_dummy_cp_rank = True
    elif reason == "pending":
        req.pending_bootstrap = True
    elif reason == "chunked":
        batch.chunked_req = req
    elif reason == "abort":
        req.to_finish = FINISH_ABORT()
    elif reason == "async":
        p.pp_async_batch_depth = 1
    elif reason == "no_mtp":
        result.next_draft_input = None
    with envs.SGLANG_PD_PP2_EARLY_KV.override(reason != "off"):
        s.maybe_enqueue_tail_kv(batch, result, event)
    event.synchronize.assert_not_called()
    s.disagg_metadata_buffers.set_buf.assert_not_called()
    s._send_kv_chunk.assert_not_called()
    if reason in ("off", "pending"):
        s._finish_prefill_kv_send(req, 7)
        assert s.send_kv_chunk.call_count == int(reason == "off")


def test_pp_token_mismatch_does_not_resend(case):
    s, _, _, req, batch, result, event = case
    s.maybe_enqueue_tail_kv(batch, result, event)
    req.start_send_idx = 2
    with pytest.raises(RuntimeError, match="Early KV metadata"):
        s._finish_prefill_kv_send(req, 8)
    s.send_kv_chunk.assert_not_called()
