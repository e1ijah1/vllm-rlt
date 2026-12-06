import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


def test_sensenova_reset_does_not_preempt_live_recurrent_state(scheduler_factory):
    scheduler = scheduler_factory(max_num_seqs=1)
    scheduler._sensenova = True
    requested = request("live")
    scheduler.add_request(requested)
    complete(scheduler, scheduler.schedule())
    assert scheduler.reset_prefix_cache(reset_running_requests=True) is False
    assert scheduler.has_request("live")
    assert scheduler.schedule().op is LoopOp.CORE


@pytest.fixture
def sensenova_scheduler(scheduler_factory):
    import torch
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

    def make(**kwargs):
        scheduler = scheduler_factory(**kwargs)
        attention = AttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16)
        mamba = MambaSpec(block_size=64, shapes=((4,),), dtypes=(torch.float32,))
        groups = [
            KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention)}),
            KVCacheGroup.from_layers({"gdn": MambaManager.layer_config(mamba)}),
        ]
        scheduler._kv_cache_manager = KVCacheManager(
            KVCacheConfig(64, [], groups), 64, 64, 4, enable_caching=False
        )
        scheduler._needs_kv_cache_zeroing = True
        scheduler._sensenova = True
        return scheduler

    return make


@pytest.mark.parametrize(
    ("prompt_len", "max_tokens", "chunk", "attention_pages"),
    [(5, 8, 8, 3), (9, 8, 12, 4), (5, 1, 8, 2), (60, 20, 64, 16)],
)
def test_sensenova_admission_reserves_lifetime_and_sends_worker_table(
    sensenova_scheduler, prompt_len, max_tokens, chunk, attention_pages
):
    scheduler = sensenova_scheduler(max_num_batched_tokens=chunk)
    pool = scheduler._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    scheduler.add_request(request("bounded", prompt=list(range(prompt_len)), max_tokens=max_tokens))
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert plan.spans[0].token_count == prompt_len
    blocks = scheduler._kv_cache_manager.get_block_ids("bounded")
    assert tuple(map(len, blocks)) == (attention_pages, 1)
    assert plan.scheduled_new_reqs[0].block_ids == blocks
    assert set(plan.new_block_ids_to_zero) == set(blocks[0])
    assert scheduler._kv_cache_manager.take_new_block_ids() == []
    assert pool.get_num_free_blocks() == free - attention_pages - 1


@pytest.mark.parametrize("finish", ["abort", "complete"])
def test_sensenova_waiter_defers_until_reserved_pages_released(sensenova_scheduler, finish):
    from vllm.v1.request import RequestStatus

    scheduler = sensenova_scheduler(max_num_batched_tokens=8)
    pool = scheduler._kv_cache_manager.block_pool
    initial_free = pool.get_num_free_blocks()
    held = pool.get_new_blocks(initial_free - 5)
    try:
        scheduler.add_request(request("first", prompt=[1] * 5, max_tokens=8))
        first = scheduler.schedule()
        first_blocks = scheduler._kv_cache_manager.get_block_ids("first")
        assert tuple(map(len, first_blocks)) == (3, 1)
        scheduler.add_request(request("second", prompt=[2] * 5, max_tokens=1))
        complete(scheduler, first)
        for _ in range(2):
            plan = scheduler.schedule()
            assert all(span.request_id == "first" for span in plan.spans)
            assert scheduler._kv_cache_manager.get_block_ids("first") == first_blocks
            complete(scheduler, plan)
        if finish == "abort":
            scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED)
        else:
            for _ in range(100):
                if not scheduler.has_request("first"):
                    break
                complete(scheduler, scheduler.schedule())
            assert not scheduler.has_request("first")
        admitted = scheduler.schedule()
        assert admitted.scheduled_new_reqs[0].req_id == "second"
        assert tuple(map(len, admitted.scheduled_new_reqs[0].block_ids)) == (2, 1)
        scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)
        complete(scheduler, admitted)
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == initial_free


def test_sensenova_abort_inflight_blocks_next_admission_until_receipt(sensenova_scheduler):
    from vllm.v1.request import RequestStatus

    scheduler = sensenova_scheduler(max_num_seqs=1, max_num_batched_tokens=8)
    scheduler.add_request(request("first", prompt=[1] * 5, max_tokens=1))
    first = scheduler.schedule()
    scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(request("second", prompt=[2] * 5, max_tokens=1))
    blocked = scheduler.schedule()
    assert not blocked.spans
    assert not blocked.scheduled_new_reqs
    complete(scheduler, first)
    next_plan = scheduler.schedule()
    assert [item.req_id for item in next_plan.scheduled_new_reqs] == ["second"]
    assert next_plan.finished_req_ids == {"first"}


def test_sensenova_over_capacity_reports_validation_error(sensenova_scheduler):
    from vllm.v1.engine import FinishReason

    scheduler = sensenova_scheduler(max_num_batched_tokens=32)
    scheduler.max_model_len = 512
    scheduler.add_request(request("oversized", prompt=list(range(20)), max_tokens=300))
    assert not scheduler.has_request("oversized")
    result = complete(scheduler, scheduler.schedule())[0].outputs[0]
    assert result.request_id == "oversized"
    assert result.finish_reason == FinishReason.ERROR
    assert result.error.code == "validation_error"
    assert "bounded output" in result.error.message


def test_sensenova_conditional_admission_rollback_releases_all_pages(
    sensenova_scheduler, monkeypatch
):
    from tests.plugin._scheduler_helpers import PRE, aborted, seed
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    scheduler = sensenova_scheduler(ouro=True, max_num_seqs=2)
    for name in ("good", "blocked"):
        seed(scheduler, name, PRE, 3, max_tokens=10)
    pool = scheduler._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    allocate = scheduler._kv_cache_manager.allocate_slots
    calls = []

    def fail_witness(req, *args, **kwargs):
        calls.append(req.request_id)
        return None if req.request_id == "blocked" else allocate(req, *args, **kwargs)

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", fail_witness)
    plan = scheduler.schedule()
    assert scheduler.last_selected_op == ScheduleOp.CORE_BEST_EFFORT
    assert calls == ["good", "blocked", "good"]
    assert plan.num_scheduled_tokens == {"good": 3}
    assert tuple(map(len, plan.scheduled_new_reqs[0].block_ids)) == (3, 1)
    assert pool.get_num_free_blocks() == free - 4
    scheduler.finish_requests(None, aborted())
    complete(scheduler, plan)
    assert pool.get_num_free_blocks() == free


def test_sensenova_request_id_reuse_after_abort(sensenova_scheduler):
    from vllm.v1.request import RequestStatus

    scheduler = sensenova_scheduler()
    scheduler.add_request(request("reused", prompt=[1] * 5, max_tokens=8))
    plan = scheduler.schedule()
    scheduler.finish_requests("reused", RequestStatus.FINISHED_ABORTED)
    complete(scheduler, plan)
    scheduler.add_request(request("reused", prompt=[2] * 3, max_tokens=1))
    plan = scheduler.schedule()
    assert plan.finished_req_ids == {"reused"}
    assert plan.scheduled_new_reqs[0].req_id == "reused"
    assert tuple(map(len, plan.scheduled_new_reqs[0].block_ids)) == (1, 1)


def test_request_depth_applies_after_prompt_and_kv_slots_survive_core_steps(scheduler_factory):
    scheduler = scheduler_factory()
    requested = request("a", loops=1)
    scheduler.add_request(requested)

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.spans[0].prefill
    assert plan.scheduled_new_reqs[0].req_id == "a"
    blocks = scheduler._kv_cache_manager.get_block_ids("a")
    complete(scheduler, plan)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert scheduler._kv_cache_manager.get_block_ids("a") == blocks
        assert not complete(scheduler, plan)
        assert requested.num_computed_tokens == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].sample
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 3
    complete(scheduler, scheduler.schedule())
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and plan.spans[0].last_core
    assert not plan.spans[0].prefill


def test_waiting_prefill_cannot_preempt_running_request(scheduler_factory, monkeypatch):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a"))
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    pending_coda = scheduler.schedule()
    assert pending_coda.op is LoopOp.CODA

    scheduler.add_request(request("b"))
    pending_prelude = scheduler.schedule()
    assert pending_prelude.op is LoopOp.PRELUDE
    complete(scheduler, pending_coda)
    complete(scheduler, pending_prelude)
    b_blocks = scheduler._kv_cache_manager.get_block_ids("b")

    allocate_slots = scheduler._kv_cache_manager.allocate_slots

    def allocate_unless_waiting(req, *args, **kwargs):
        if req.request_id == "c":
            return None
        return allocate_slots(req, *args, **kwargs)

    monkeypatch.setattr(scheduler._kv_cache_manager, "allocate_slots", allocate_unless_waiting)
    scheduler.add_request(request("c"))
    decode = scheduler.schedule()
    assert decode.op is LoopOp.PRELUDE
    assert [span.request_id for span in decode.spans] == ["a"]
    assert scheduler.get_request_counts() == (2, 1)
    assert scheduler._kv_cache_manager.get_block_ids("b") == b_blocks
    assert not decode.finished_req_ids


def test_prefix_hit_requires_the_final_op(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    prompt = list(range(8))
    scheduler = scheduler_factory(prefix=True)
    scheduler.add_request(request("a", prompt=prompt, block_hasher=hasher))
    other = request("b", prompt=prompt, block_hasher=hasher)
    for _ in range(4):
        plan = scheduler.schedule()
        assert plan.op is not LoopOp.CODA
        complete(scheduler, plan)
        assert scheduler._kv_cache_manager.get_computed_blocks(other)[1] == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, coda)
    assert scheduler._kv_cache_manager.get_computed_blocks(other)[1] == 4


def test_adaptive_decode_does_not_issue_a_deeper_step_before_exit(scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, ouro=True)
    requested = request("a", threshold=0.5)
    scheduler.add_request(requested)
    for depth in range(4):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert plan.spans[0].depth == depth and not plan.spans[0].check_exit
        complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.spans[0].check_exit
    assert scheduler.schedule().op is None
    result = LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[43]], exit_depths=(0,))
    assert scheduler.update_from_output(plan, result)[0].outputs[0].new_token_ids == [43]
    assert requested.num_computed_tokens == 4
    allocated = scheduler._kv_cache_manager.get_block_ids("a")
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler._kv_cache_manager.get_block_ids("a") == allocated
    assert scheduler.schedule().spans[0].depth == 0


@pytest.mark.parametrize("grouped", [False, True], ids=["native-coda", "worker-group"])
def test_final_op_preserves_generation_logprobs(scheduler_factory, grouped):
    import numpy as np
    from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory()
    req = request("a")
    req.sampling_params.logprobs = 0
    scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    scores = LogprobsLists(np.array([[42]]), np.array([[-0.5]]), np.array([1]))
    kwargs = dict(req_ids=["a"], sampled_token_ids=[[42]])
    if grouped:
        output = LoopModelRunnerOutput(**kwargs, logprobs_by_request={"a": scores})
    else:
        output = ModelRunnerOutput(**kwargs, logprobs=scores)
    result = scheduler.update_from_output(coda, output)[0].outputs[0]
    assert result.new_token_ids == [42]
    assert result.new_logprobs is not None
    assert result.new_logprobs.logprobs.tolist() == [[-0.5]]
