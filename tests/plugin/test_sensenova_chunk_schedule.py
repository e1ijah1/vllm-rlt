from dataclasses import replace

import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.mark.parametrize("prompt_length", [1, 2, 3, 4])
def test_sensenova_full_prefill_completes_in_order(scheduler_factory, prompt_length):
    scheduler = scheduler_factory(max_num_seqs=1, max_num_batched_tokens=4)
    scheduler.layout = replace(scheduler.layout, num_loops=2, variable_depth=False)
    scheduler._sensenova = True
    scheduler._mixed_prefill_core = False
    scheduler.add_request(request("prompt", prompt=list(range(1, prompt_length + 1)), max_tokens=1))
    observed = []
    for _ in range(32):
        plan = scheduler.schedule()
        if not plan.spans:
            break
        assert len(plan.spans) == 1
        span = plan.spans[0]
        observed.append((plan.op, span.token_start, span.token_count, span.depth, span.sample))
        complete(scheduler, plan)
        if not scheduler.has_request("prompt"):
            break
    assert observed == [
        (LoopOp.PRELUDE, 0, prompt_length, 0, False),
        (LoopOp.CORE, 0, prompt_length, 0, False),
        (LoopOp.CORE, 0, prompt_length, 1, False),
        (LoopOp.CODA, 0, prompt_length, 1, True),
    ]
    assert scheduler._kv_cache_manager.block_pool.get_num_free_blocks() == 63


@pytest.mark.parametrize("threshold", [0, 3])
def test_sensenova_oversized_prompt_reports_validation_error(scheduler_factory, threshold):
    from vllm.v1.engine import FinishReason

    scheduler = scheduler_factory(
        max_num_seqs=1, max_num_batched_tokens=4, long_prefill_token_threshold=threshold
    )
    scheduler._sensenova = True
    limit = 3 if threshold else 4
    scheduler.add_request(request("oversized", prompt=[1] * (limit + 1), max_tokens=1))
    assert not scheduler.has_request("oversized")
    output = complete(scheduler, scheduler.schedule())[0].outputs[0]
    assert output.finish_reason == FinishReason.ERROR
    assert output.error.code == "validation_error"
    assert f"at most {limit}" in output.error.message


def test_sensenova_prompt_over_prefill_window_is_rejected(scheduler_factory):
    from vllm.v1.engine import FinishReason

    scheduler = scheduler_factory(max_num_seqs=1, max_num_batched_tokens=4)
    scheduler.layout = replace(scheduler.layout, num_loops=2, variable_depth=False)
    scheduler._sensenova = True
    scheduler.prefill_window = 6
    scheduler.add_request(request("oversized", prompt=[1] * 4, max_tokens=1))
    output = complete(scheduler, scheduler.schedule())[0].outputs[0]
    assert output.finish_reason == FinishReason.ERROR
    assert "at most 3" in output.error.message


def test_sensenova_waits_for_full_prefill_capacity(scheduler_factory):
    scheduler = scheduler_factory(max_num_seqs=1, max_num_batched_tokens=4)
    scheduler.layout = replace(scheduler.layout, num_loops=2, variable_depth=False)
    scheduler._sensenova = True
    scheduler.add_request(request("prompt", prompt=[1] * 4, max_tokens=1))
    scheduler.prefill_window = 6
    assert not scheduler.schedule().spans
    assert scheduler.has_request("prompt")
    scheduler.prefill_window = 8
    plan = scheduler.schedule()
    assert [(span.token_start, span.token_count) for span in plan.spans] == [(0, 4)]


def test_sensenova_waits_for_full_kv_reservation(scheduler_factory):
    scheduler = scheduler_factory(max_num_seqs=1, max_num_batched_tokens=8)
    scheduler._sensenova = True
    pool = scheduler._kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    try:
        scheduler.add_request(request("prompt", prompt=[1] * 8, max_tokens=1))
        assert not scheduler.schedule().spans
        assert scheduler.has_request("prompt")
    finally:
        pool.free_blocks(held)
    plan = scheduler.schedule()
    assert [(span.token_start, span.token_count) for span in plan.spans] == [(0, 8)]
