# SPDX-License-Identifier: Apache-2.0
import pickle
from contextlib import nullcontext
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.scheduler import SchedulerConfig
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import RequestStatus


def make_request(request_id, position=97):
    return SimpleNamespace(
        request_id=request_id,
        status=RequestStatus.RUNNING,
        is_prefill_chunk=False,
        num_prompt_tokens=64,
        max_tokens=512,
        num_computed_tokens=position,
        num_in_flight_tokens=0,
        num_tokens=position + 1,
        num_output_tokens=position + 1 - 64,
    )


def allocate(cache, request, num_tokens=8):
    return cache.allocate_slots(
        request, num_tokens, num_lookahead_tokens=7, delay_cache_blocks=True
    )


@pytest.fixture
def setup_cache():
    from vllm_ascend.core.dspark_next_page import DraftPageReservations

    def setup(blocks=20):
        common = {"num_kv_heads": 1, "head_size": 32}
        target = FullAttentionSpec(block_size=256, dtype=torch.float16, **common)
        draft = SlidingWindowSpec(
            block_size=128, sliding_window=64, dtype=torch.bfloat16, is_draft=True, **common
        )
        config = KVCacheConfig(
            blocks, [], [KVCacheGroupSpec(["target"], target), KVCacheGroupSpec(["draft"], draft)]
        )
        cache = KVCacheManager(config, 1024, 256, 128, enable_caching=True)
        reserves = DraftPageReservations(cache)
        request = make_request("r")
        allocate(cache, request)
        cache.take_new_block_ids()
        return cache, reserves, request

    return setup


def prepare(reserves, request):
    return reserves.prepare([request], {request.request_id: 8}, lookahead=7, threshold=16)


def test_evict_hashed_head_and_publish_on_crossing(setup_cache):
    cache, reserves, request = setup_cache(blocks=4)
    pool = cache.block_pool
    visible = cache.get_block_ids("r")
    head = next(pool.free_block_queue.iter_blocks_after(None))
    key = b"cached-prefix-key"
    pool._insert_block_hash(key, head, 128)
    assert pool.cached_block_hash_to_block.get_one_block(key) is head

    assert prepare(reserves, request) == [head.block_id]
    assert pool.cached_block_hash_to_block.get_one_block(key) is None
    assert head.block_hash is None
    assert pool.get_num_free_blocks() == 0
    assert cache.get_block_ids("r") == visible
    assert cache.take_new_block_ids() == []

    request.num_computed_tokens = 113
    assert allocate(cache, request).get_block_ids() == ([], [])
    request.num_computed_tokens = 114
    assert allocate(cache, request).get_block_ids() == ([], [head.block_id])
    assert allocate(cache, request).get_block_ids() == ([], [])
    assert cache.take_new_block_ids() == []


def test_additional_draft_and_target_pages_still_zero(setup_cache):
    cache, reserves, request = setup_cache()
    (spare,) = prepare(reserves, request)
    target, draft = allocate(cache, request, num_tokens=170).get_block_ids()
    assert len(target) == 1
    assert len(draft) == 2
    assert draft[0] == spare
    assert sorted(cache.take_new_block_ids()) == sorted(target + draft[1:])


def test_pressure_reclaims_then_retries_original_allocation(setup_cache):
    cache, reserves, request = setup_cache(blocks=5)
    (spare,) = prepare(reserves, request)
    assert allocate(cache, make_request("other")) is not None
    assert not reserves.pages
    assert spare in cache.take_new_block_ids()


@pytest.mark.parametrize("deferred", [False, True])
def test_request_release_accounts_for_unpublished_page(setup_cache, deferred):
    cache, reserves, request = setup_cache()
    (spare,) = prepare(reserves, request)
    if deferred:
        free_before = cache.block_pool.get_num_free_blocks()
        held = cache.pop_blocks_for_free(request)
        assert [block.block_id for block in held].count(spare) == 1
        assert cache.block_pool.get_num_free_blocks() == free_before
        cache.block_pool.free_blocks(reversed(held))
    else:
        cache.free(request)
    assert not reserves.pages
    assert cache.block_pool.get_num_free_blocks() == 19


def test_scheduler_output_preserves_fields_and_preparation_through_pickle(setup_cache):
    from vllm_ascend.core.dspark_next_page import DSparkNextPageAsyncScheduler

    _, reserves, request = setup_cache()
    scheduler = object.__new__(DSparkNextPageAsyncScheduler)
    scheduler._draft_pages = reserves
    scheduler.requests = {"r": request}
    scheduler.num_lookahead_tokens = 7
    scheduler.num_spec_tokens = 7
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"r": 8}
    output.new_block_ids_to_zero = [55]
    scheduler._prepare_draft_pages(output)
    prepared = reserves.pages["r"].block_id
    copied = pickle.loads(pickle.dumps(output, protocol=pickle.HIGHEST_PROTOCOL))
    assert copied.draft_block_ids_to_prepare == [prepared]
    assert copied.new_block_ids_to_zero == [55]


@pytest.mark.parametrize("enabled,async_scheduling", [(False, True), (True, True), (True, False)])
def test_additional_config_selects_the_matching_scheduler(monkeypatch, enabled, async_scheduling):
    from vllm_ascend import platform
    from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
    from vllm_ascend.core.dspark_next_page import DSparkNextPageAsyncScheduler, DSparkNextPageScheduler

    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    monkeypatch.setattr(platform, "refresh_block_size", lambda _: None)
    config = SimpleNamespace(
        use_v2_model_runner=True,
        kv_transfer_config=None,
        cache_config=None,
        speculative_config=SimpleNamespace(method="dspark"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm5_next_text")),
        parallel_config=SimpleNamespace(
            worker_cls="already_selected",
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SchedulerConfig(max_model_len=1024, is_encoder_decoder=False, async_scheduling=async_scheduling),
    )
    options = {"dspark_prepare_next_page": True} if enabled else {}
    ascend_config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), **options)
    platform._setup_worker_and_scheduler(config, ascend_config)
    if enabled:
        selected = DSparkNextPageAsyncScheduler if async_scheduling else DSparkNextPageScheduler
        assert config.scheduler_config.get_scheduler_cls() is selected
    else:
        assert config.scheduler_config.scheduler_cls is None


@pytest.mark.parametrize(
    ("mode", "num_reqs", "uniform", "ubatches", "loras", "layout", "eligible"),
    [
        ("FULL", 1, 3, 1, 0, True, True),
        ("FULL", 9, 5, 1, 0, True, True),
        ("PIECEWISE", 9, 5, 1, 0, True, False),
        ("FULL", None, 5, 1, 0, True, False),
        ("FULL", 9, None, 1, 0, True, False),
        ("FULL", 9, 5, 2, 0, True, False),
        ("FULL", 9, 5, 1, 2, True, False),
        ("FULL", 9, 5, 1, 0, False, False),
    ],
)
def test_capture_selects_zero_plan_for_descriptor(
    monkeypatch, mode, num_reqs, uniform, ubatches, loras, layout, eligible
):
    from vllm_ascend.worker.v2 import aclgraph_utils

    manager = object.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.device = torch.device("cpu")
    target = SimpleNamespace(zero_layout=object() if layout else None, zero_window=Mock())
    manager._capturing_target = target
    desc = SimpleNamespace(
        cg_mode=getattr(aclgraph_utils.CUDAGraphMode, mode),
        num_tokens=(num_reqs or 9) * (uniform or 5),
        num_reqs=num_reqs,
        uniform_token_count=uniform,
        num_ubatches=ubatches,
        num_active_loras=loras,
    )
    constructor = Mock()
    select_stream = Mock()
    monkeypatch.setattr(aclgraph_utils, "ZeroWindowPlan", constructor)
    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "_capture_stream", lambda self, d: select_stream(d))

    assert manager._capture_stream(desc) is select_stream.return_value
    select_stream.assert_called_once_with(desc)
    if eligible:
        constructor.assert_called_once_with(target.zero_layout, manager.device, num_reqs)
        assert target.zero_window is constructor.return_value
    else:
        constructor.assert_not_called()
        assert target.zero_window is None


@pytest.mark.parametrize(
    ("mode", "ids", "windows", "capacity", "failure", "use_plan"),
    [
        ("relay", [], 13, 8, False, False),
        ("relay", [27, 33, 41, 58, 65, 72], 13, 8, False, True),
        ("updatable", [27, 33], 3, 2, False, True),
        ("relay", [27, 33, 41], 13, 2, False, False),
        ("relay", [27], 0, 2, False, False),
        ("other_graph", [27], 13, 2, False, False),
        ("eager", [27], 13, 2, False, False),
        ("relay", [27, 33], 13, 2, True, True),
    ],
)
def test_worker_prepared_page_zero(monkeypatch, mode, ids, windows, capacity, failure, use_plan):
    from vllm_ascend.worker.v2 import aclgraph_utils, model_runner

    runner = object.__new__(model_runner.NPUModelRunner)
    runner._draft_prepare_ids = None
    runner.kv_block_zeroer = Mock()
    for name in ("ascend_config", "vllm_config", "model_state", "kvpp", "_start_dump_data", "_maybe_send_draft_kv"):
        setattr(runner, name, Mock())
    runner.attn_groups = []
    runner.model_state.prepare_engram = None
    runner.model_state.device_metadata = None

    manager = object.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.model_runner = runner
    manager.update_stream = Mock()
    manager.vllm_config = runner.vllm_config
    desc = Mock(num_tokens=24)
    plan = Mock(num_windows=windows, max_ids=capacity)
    graph = SimpleNamespace(capture_resources={aclgraph_utils.ZeroWindowPlan: plan})
    # A graph with the same token count must never use the first graph's plan.
    other_desc = Mock(num_tokens=24)
    manager.graphs = {desc: graph, other_desc: SimpleNamespace(capture_resources={})}

    monkeypatch.setattr(aclgraph_utils, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(aclgraph_utils, "_get_graph_update_backend", lambda _: None)
    monkeypatch.setattr(aclgraph_utils, "use_updatable_graph", lambda _: mode == "updatable")
    for name in ("has_kv_transfer_group", "should_skip_allreduce_across_dp_group"):
        monkeypatch.setattr(model_runner, name, lambda *args: False)
    for name in ("_start_profiling_chunk_timing", "_finish_profiling_chunk_timing"):
        monkeypatch.setattr(model_runner, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(model_runner.GPUModelRunner, "update_requests", lambda *args: None)

    def replay(*args):
        if use_plan:
            plan.set_block_ids.assert_called_once_with(ids)
        plan.clear_block_ids.assert_not_called()
        if failure:
            raise RuntimeError("replay failed")

    monkeypatch.setattr(manager, "_graph_relay", replay)
    monkeypatch.setattr(manager, "_updatable_graph_replay", replay)

    def forward(self, output, **kwargs):
        self.update_requests(output)
        if mode != "eager":
            manager.run_fullgraph(other_desc if mode == "other_graph" else desc)

    monkeypatch.setattr(model_runner.GPUModelRunner, "execute_model", forward)
    output = SchedulerOutput.make_empty()
    if ids:
        output.draft_block_ids_to_prepare = ids
    execute = unwrap(model_runner.NPUModelRunner.execute_model)
    if failure:
        with pytest.raises(RuntimeError, match="replay failed"):
            execute(runner, output)
    else:
        execute(runner, output)

    if use_plan:
        plan.set_block_ids.assert_called_once_with(ids)
        plan.clear_block_ids.assert_called_once_with()
    else:
        plan.set_block_ids.assert_not_called()
        plan.clear_block_ids.assert_not_called()
    if ids and (not use_plan or failure):
        runner.kv_block_zeroer.zero_block_ids.assert_called_once_with(ids)
    else:
        runner.kv_block_zeroer.zero_block_ids.assert_not_called()
    assert not runner._draft_prepare_ids
