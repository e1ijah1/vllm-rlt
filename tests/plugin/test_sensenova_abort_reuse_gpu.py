import os

import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("phase", ["prelude", "core0", "core1", "coda"])
def test_sensenova_abort_inflight_then_reuse(phase, monkeypatch):
    model = os.environ.get("SENSENOVA_MODEL")
    if os.environ.get("SENSENOVA_ABORT_REUSE_OPT_IN") != "1" or not model:
        pytest.skip("set SENSENOVA_ABORT_REUSE_OPT_IN=1 and SENSENOVA_MODEL")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("an explicitly selected CUDA_VISIBLE_DEVICES is required")
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "0") != "0":
        pytest.fail("this reproduction requires in-process engine execution")

    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.core.request import LoopRequest
    from vllm_rlt.plugin import register

    register()
    args = EngineArgs(
        model=model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=320,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        mamba_ssm_cache_dtype="float32",
        async_scheduling=False,
        enforce_eager=True,
        distributed_executor_backend="uni",
        gpu_memory_utilization=0.80,
        disable_log_stats=True,
        scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler",
        worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
    )
    held = {}
    engine = LLMEngine.from_engine_args(args, enable_multiprocessing=False)
    try:
        core = engine.engine_core.engine_core
        scheduler = core.scheduler
        assert core.batch_queue is None
        assert scheduler.prefill_chunk_size == 128
        runner = core.model_executor.driver_worker.worker.model_runner
        managers = scheduler._kv_cache_manager.coordinator.single_type_managers
        assert any(isinstance(manager, MambaManager) for manager in managers)
        assert any(manager.records_new_block_ids for manager in managers)
        target = {
            "prelude": (LoopOp.PRELUDE, 0),
            "core0": (LoopOp.CORE, 0),
            "core1": (LoopOp.CORE, 1),
            "coda": (LoopOp.CODA, 1),
        }[phase]
        prompt = [760, 6511, 314, 9338, 369]
        other_prompt = [9419, 11, 1814, 0]
        request_id = "sensenova-abort-reuse"

        def add(tokens):
            core.add_request(
                LoopRequest(
                    request_id=request_id,
                    prompt_token_ids=tokens,
                    sampling_params=SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
                    pooling_params=None,
                )
            )
            assert scheduler.has_request(request_id)

        def drain():
            tokens = []
            for _ in range(64):
                if not scheduler.has_requests():
                    return tokens
                outputs, executed = core.step()
                core.post_step(executed)
                for batch in outputs.values():
                    for result in batch.outputs:
                        assert result.request_id == request_id
                        assert result.error is None
                        tokens.extend(result.new_token_ids)
            pytest.fail("engine did not finish within 64 steps")

        add(prompt)
        baseline = drain()
        assert baseline == [11751, 13, 198]
        assert request_id not in runner.req_states.req_id_to_index
        assert request_id not in runner._loop_states

        observed = {"armed": True, "aborted": False, "removed": False, "cleaned": False}
        schedule = scheduler.schedule
        execute = core.model_executor.execute_model
        abort = core.abort_requests
        finish = runner.finish_requests
        update_loop = runner._update_loop_requests
        add_requests = runner.add_requests
        zero = runner.kv_block_zeroer.zero_block_ids

        def capture_schedule(*args, **kwargs):
            plan = schedule(*args, **kwargs)
            if plan.scheduled_new_reqs:
                blocks = tuple(tuple(group) for group in plan.scheduled_new_reqs[0].block_ids)
                if observed["armed"]:
                    observed["old_blocks"] = blocks
                else:
                    observed["new_blocks"] = blocks
                    observed["new_zero"] = set(plan.new_block_ids_to_zero or ())
                    assert plan.finished_req_ids == {request_id}
            return plan

        def dispatch(plan, *args, **kwargs):
            result = execute(plan, *args, **kwargs)
            if observed["armed"] and plan.spans:
                span = plan.spans[0]
                if (plan.op, span.depth) == target:
                    assert span.request_id == request_id and span.prefill
                    assert span.token_start == 0 and span.token_end == len(other_prompt)
                    assert scheduler._request_states[request_id].request.num_computed_tokens < len(
                        other_prompt
                    )
                    assert scheduler._request_states[request_id].num_in_flight_spans == 1
                    observed["old_slot"] = runner.req_states.req_id_to_index[request_id]
                    core.aborts_queue.put_nowait([request_id])
                    observed["armed"] = False
                    observed["queued"] = True
            return result

        def abort_inflight(ids):
            assert ids == [request_id]
            assert scheduler._request_states[request_id].num_in_flight_spans == 1
            result = abort(ids)
            assert scheduler.has_request(request_id)
            for manager, block_ids in zip(managers, observed["old_blocks"]):
                for block_id in block_ids:
                    if block_id:
                        assert manager.block_pool.blocks[block_id].ref_cnt > 0
            observed["aborted"] = True
            return result

        def cleanup_loop(plan):
            result = update_loop(plan)
            if request_id in plan.finished_req_ids:
                assert request_id not in runner._loop_states
                assert request_id not in runner._draft_states
                observed["cleaned"] = True
            return result

        def finish_worker(plan):
            result = finish(plan)
            if request_id in plan.finished_req_ids:
                assert request_id not in runner.req_states.req_id_to_index
                observed["removed"] = True
            return result

        def add_worker(plan):
            result = add_requests(plan)
            if request_id in plan.finished_req_ids and plan.scheduled_new_reqs:
                observed["new_slot"] = runner.req_states.req_id_to_index[request_id]
            return result

        def zero_blocks(block_ids):
            observed.setdefault("zero_calls", []).append(set(block_ids))
            return zero(block_ids)

        monkeypatch.setattr(scheduler, "schedule", capture_schedule)
        monkeypatch.setattr(core.model_executor, "execute_model", dispatch)
        monkeypatch.setattr(core, "abort_requests", abort_inflight)
        monkeypatch.setattr(runner, "_update_loop_requests", cleanup_loop)
        monkeypatch.setattr(runner, "finish_requests", finish_worker)
        monkeypatch.setattr(runner, "add_requests", add_worker)
        monkeypatch.setattr(runner.kv_block_zeroer, "zero_block_ids", zero_blocks)

        add(other_prompt)
        for _ in range(8):
            outputs, executed = core.step()
            core.post_step(executed)
            assert not outputs or all(not batch.outputs for batch in outputs.values())
            if observed["aborted"]:
                break
        assert observed.get("queued") and observed["aborted"]
        assert not scheduler.has_request(request_id)
        assert request_id in runner.req_states.req_id_to_index
        assert scheduler.has_finished_requests()
        for manager, block_ids in zip(managers, observed["old_blocks"]):
            for block_id in block_ids:
                if block_id:
                    assert manager.block_pool.blocks[block_id].ref_cnt == 0

        pools = {manager.block_pool for manager in managers}
        for pool in pools:
            needed = {
                block_id
                for manager, block_ids in zip(managers, observed["old_blocks"])
                if manager.block_pool is pool
                for block_id in block_ids
                if block_id
            }
            held[pool] = []
            captured = {}
            while needed:
                assert pool.get_num_free_blocks() > 0
                block = pool.get_new_blocks(1)[0]
                if block.block_id in needed:
                    captured[block.block_id] = block
                    needed.remove(block.block_id)
                else:
                    held[pool].append(block)
            for manager, block_ids in reversed(list(zip(managers, observed["old_blocks"]))):
                if manager.block_pool is pool:
                    pool.free_blocks([captured[block_id] for block_id in block_ids if block_id])

        add(prompt)
        actual = drain()
        assert observed["cleaned"] and observed["removed"]
        assert observed["new_slot"] == observed["old_slot"]
        assert actual == baseline
        assert request_id not in runner.req_states.req_id_to_index
        assert request_id not in runner._loop_states
        reused_attention = set()
        reused_mamba = set()
        for manager, old, new in zip(managers, observed["old_blocks"], observed["new_blocks"]):
            reused = (set(old) & set(new)) - {0}
            if isinstance(manager, MambaManager):
                reused_mamba.update(reused)
            elif manager.records_new_block_ids:
                reused_attention.update(reused)
        assert reused_attention, "no attention block was reused; reproduction is inconclusive"
        assert reused_mamba, "no Mamba block was reused; reproduction is inconclusive"
        assert reused_attention <= observed["new_zero"]
        assert any(reused_attention <= call for call in observed.get("zero_calls", []))
    finally:
        for pool, blocks in held.items():
            pool.free_blocks(blocks)
        engine.engine_core.shutdown()
