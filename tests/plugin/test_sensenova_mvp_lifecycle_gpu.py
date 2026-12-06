import json
import os
from pathlib import Path

import pytest


def _release_process_caches():
    """Drop process-wide caches between in-process engine rebuilds.

    flashinfer keeps scratch buffers in module-level dicts, the forward context
    is a module-level global, and captured log records keep the traceback of an
    injected execution failure. After a torn-down engine these can still
    reference model storage, so the next engine built in the same process runs
    out of device memory.
    """
    import gc
    import logging

    import torch
    from flashinfer import utils as flashinfer_utils
    from vllm import forward_context

    from vllm_rlt.worker.loop_execution import loop_execution

    for name in ("_cache_buf", "_cache_buf_retired", "_stream_cache_buf",
                 "_stream_cache_mem_pools"):
        cache = getattr(flashinfer_utils, name, None)
        if isinstance(cache, dict):
            cache.clear()
    forward_context._forward_context = None
    loop_execution.set(None)
    for obj in gc.get_objects():
        if isinstance(obj, logging.LogRecord) and obj.exc_info is not None:
            obj.exc_info = None
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.gpu
def test_sensenova_mvp_lifecycle_gpu(monkeypatch):
    model_path = os.environ.get("SENSENOVA_MODEL")
    if os.environ.get("SENSENOVA_MVP_LIFECYCLE_OPT_IN") != "1" or not model_path:
        pytest.skip("set SENSENOVA_MVP_LIFECYCLE_OPT_IN=1 and SENSENOVA_MODEL")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("an explicitly selected CUDA_VISIBLE_DEVICES is required")
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "0") != "0":
        pytest.fail("this test requires in-process engine execution")

    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import get_forward_context
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.core.request import LoopRequest
    from vllm_rlt.plugin import register
    from vllm_rlt.worker.loop_execution import loop_execution

    register()
    args = EngineArgs(
        model=model_path,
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
    prompt_a = [760, 6511, 314, 9338, 369]
    prompt_b = [9419, 11, 1814, 0, 760]
    expected_trace = (
        [(i, 0) for i in range(28)]
        + [(i, 1) for i in range(4, 28)]
        + [(i, 0) for i in range(28, 32)]
    )
    artifact = Path(
        os.environ.get("SENSENOVA_LIFECYCLE_ARTIFACT", "/tmp/sensenova-mvp-lifecycle.json")
    )
    evidence = {"runs": [], "instrumentation": "device snapshots synchronize the CUDA stream"}
    held = {}

    def start_engine():
        return LLMEngine.from_engine_args(args, enable_multiprocessing=False)

    def run_engine(engine, requests, patch):
        core = engine.engine_core.engine_core
        scheduler = core.scheduler
        runner = core.model_executor.driver_worker.worker.model_runner
        model = runner.model
        managers = scheduler._kv_cache_manager.coordinator.single_type_managers
        pools = {manager.block_pool for manager in managers}
        initial_free = {pool: pool.get_num_free_blocks() for pool in pools}
        assert core.batch_queue is None
        assert model._plan == tuple(physical for physical, _ in expected_trace)
        assert model._plan[4] == model._plan[28] == 4
        layer_types = [model.model.layers[i].layer_type for i in model._plan]
        assert layer_types.count("linear_attention") == 42
        assert layer_types.count("full_attention") == 14
        for physical in (4, 7):
            first = model.model.layers[physical]
            second = model.model.pass_layers[physical - model._start]
            first_params = dict(first.named_parameters())
            second_params = dict(second.named_parameters())
            common = first_params.keys() & second_params.keys()
            assert common
            assert all(first_params[name] is second_params[name] for name in common)
            assert all(
                first_params[name].data_ptr() == second_params[name].data_ptr() for name in common
            )

        original_layer = model._layer
        original_schedule = scheduler.schedule
        active = {}
        result = []

        def schedule(*args, **kwargs):
            plan = original_schedule(*args, **kwargs)
            if plan.scheduled_new_reqs:
                active["blocks"] = tuple(tuple(g) for g in plan.scheduled_new_reqs[0].block_ids)
            return plan

        def layer(physical, depth, positions, hidden):
            step = loop_execution.get()
            assert step is not None and len(step.ordered_spans) == 1
            span = step.ordered_spans[0]
            assert span.request_id == active["request_id"]
            stage = (step.op.value, span.depth, span.token_start, span.token_count)
            assert torch.cuda.current_stream() == runner.main_stream
            active["visits"].append((physical, depth, stage))
            output = original_layer(physical, depth, positions, hidden)
            if physical in (4, 7) and step.op is LoopOp.CORE:
                visit = (
                    model.model.layers[physical]
                    if depth == 0
                    else model.model.pass_layers[physical - model._start]
                )
                context = get_forward_context()
                if physical == 4:
                    module = visit.linear_attn
                    metadata = context.attn_metadata[module.prefix]
                    indices = metadata.non_spec_state_indices_tensor.detach().cpu().tolist()
                    assert len(indices) == 1 and indices[0] > 0
                    slot = indices[0]
                    caches = module.kv_cache
                    assert len(caches) == 2
                    tensors = [tensor[slot] for tensor in caches]
                else:
                    module = visit.self_attn.attn
                    metadata = context.attn_metadata[module.layer_name]
                    mapping = context.slot_mapping[module.layer_name].detach().cpu().tolist()
                    assert len(mapping) == span.token_count and all(i >= 0 for i in mapping)
                    slot = int(metadata.block_table[0, 0].item())
                    assert slot > 0
                    tensors = [module.kv_cache[slot]]
                snapshot = [tensor.detach().cpu().clone() for tensor in tensors]
                active["states"][(span.token_start, physical, depth)] = snapshot
                active["identities"].append(
                    {
                        "stage": stage,
                        "physical": physical,
                        "depth": depth,
                        "slot": slot,
                        "addresses": [tensor.data_ptr() for tensor in tensors],
                        "ranges": [
                            [
                                tensor.data_ptr(),
                                tensor.data_ptr()
                                + tensor.element_size()
                                * (
                                    1
                                    + sum(
                                        (size - 1) * stride
                                        for size, stride in zip(tensor.shape, tensor.stride())
                                    )
                                ),
                            ]
                            for tensor in tensors
                        ],
                        "mapping": mapping if physical == 7 else indices,
                    }
                )
            return output

        patch.setattr(scheduler, "schedule", schedule)
        patch.setattr(model, "_layer", layer)

        def force_reuse(blocks):
            for pool in pools:
                needed = {
                    block_id
                    for manager, ids in zip(managers, blocks)
                    if manager.block_pool is pool
                    for block_id in ids
                    if block_id
                }
                captured = {}
                held.setdefault(pool, [])
                while needed:
                    assert pool.get_num_free_blocks() > 0
                    block = pool.get_new_blocks(1)[0]
                    if block.block_id in needed:
                        captured[block.block_id] = block
                        needed.remove(block.block_id)
                    else:
                        held[pool].append(block)
                for manager, ids in reversed(list(zip(managers, blocks))):
                    if manager.block_pool is pool:
                        pool.free_blocks(
                            [captured.pop(block_id) for block_id in ids if block_id in captured]
                        )
                assert not captured

        for index, (request_id, prompt) in enumerate(requests):
            active.clear()
            active.update(request_id=request_id, visits=[], states={}, identities=[])
            torch.cuda.synchronize()
            core.add_request(
                LoopRequest(
                    request_id=request_id,
                    prompt_token_ids=prompt,
                    sampling_params=SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
                    pooling_params=None,
                )
            )
            tokens = []
            for _ in range(64):
                if not scheduler.has_requests():
                    break
                outputs, executed = core.step()
                core.post_step(executed)
                for batch in outputs.values():
                    for output in batch.outputs:
                        assert output.request_id == request_id and output.error is None
                        tokens.extend(output.new_token_ids)
            assert not scheduler.has_requests()
            torch.cuda.synchronize()
            blocks = active["blocks"]
            for manager, ids in zip(managers, blocks):
                assert all(
                    manager.block_pool.blocks[block_id].ref_cnt == 0 for block_id in ids if block_id
                )
            for pool in pools:
                assert pool.get_num_free_blocks() + len(held.get(pool, [])) == initial_free[pool]
            visits = active["visits"]
            assert len(visits) == 3 * len(expected_trace)
            for offset, position in enumerate((0, len(prompt), len(prompt) + 1)):
                trace = visits[offset * 56 : (offset + 1) * 56]
                assert [(physical, depth) for physical, depth, _ in trace] == expected_trace
                assert all(stage[2] == position for _, _, stage in trace)
                assert all(stage[3] == (len(prompt) if offset == 0 else 1) for _, _, stage in trace)
                assert [trace[i][2][:2] for i in (0, 4, 28, 52)] == [
                    ("prelude", 0),
                    ("core", 0),
                    ("core", 1),
                    ("coda", 1),
                ]
            assert len(active["states"]) == 12
            for position in (0, len(prompt), len(prompt) + 1):
                for physical in (4, 7):
                    first = next(
                        x
                        for x in active["identities"]
                        if x["stage"][2] == position
                        and x["physical"] == physical
                        and x["depth"] == 0
                    )
                    second = next(
                        x
                        for x in active["identities"]
                        if x["stage"][2] == position
                        and x["physical"] == physical
                        and x["depth"] == 1
                    )
                    for lo1, hi1 in first["ranges"]:
                        for lo2, hi2 in second["ranges"]:
                            assert hi1 <= lo2 or hi2 <= lo1
            record = {
                "request_id": request_id,
                "tokens": tokens,
                "blocks": blocks,
                "identities": list(active["identities"]),
                "visits": visits,
            }
            evidence["runs"].append(record)
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(json.dumps(evidence, indent=2))
            result.append((tokens, dict(active["states"]), record))
            if index + 1 < len(requests):
                force_reuse(blocks)
        return result, (core, scheduler, runner, active)

    baseline_engine = start_engine()
    try:
        with monkeypatch.context() as patch:
            baseline, isolated = run_engine(baseline_engine, [("isolated-a", prompt_a)], patch)
        del isolated
    finally:
        baseline_engine.engine_core.shutdown()
    del baseline_engine
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    _release_process_caches()

    engine = start_engine()
    try:
        patch = monkeypatch.context()
        with patch as instrument:
            runs, (core, scheduler, runner, active) = run_engine(
                engine,
                [("first-a", prompt_a), ("middle-b", prompt_b), ("last-a", prompt_a)],
                instrument,
            )
        for current in (runs[0], runs[2]):
            assert current[0] == baseline[0][0]
            assert current[1].keys() == baseline[0][1].keys()
            for key in current[1]:
                for actual, expected in zip(current[1][key], baseline[0][1][key]):
                    assert torch.equal(actual, expected), f"state mismatch at {key}"
        for previous, current in zip(runs, runs[1:]):
            for physical in (4, 7):
                for depth in (0, 1):
                    old = next(
                        x
                        for x in previous[2]["identities"]
                        if x["physical"] == physical and x["depth"] == depth
                    )
                    new = next(
                        x
                        for x in current[2]["identities"]
                        if x["physical"] == physical and x["depth"] == depth
                    )
                    assert (old["slot"], old["addresses"]) == (new["slot"], new["addresses"]), (
                        old,
                        new,
                    )
        evidence["sequential_isolation"] = "passed with explicit device synchronization"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps(evidence, indent=2))
    finally:
        torch.cuda.synchronize()
        for pool, blocks in held.items():
            pool.free_blocks(blocks)
        engine.engine_core.shutdown()
    monkeypatch.undo()
    held.clear()
    del engine, core, scheduler, runner, active
    gc.collect()
    torch.cuda.empty_cache()
    _release_process_caches()

    # A rebuilt engine must reproduce the isolated baseline. It is built before
    # the failure injection below: an exception raised through the model
    # forward leaves device memory referenced from outside the garbage
    # collector's view, so an engine built afterwards cannot fit on the device.
    rebuilt_engine = start_engine()
    try:
        with monkeypatch.context() as patch:
            rebuilt, rebuilt_state = run_engine(rebuilt_engine, [("rebuilt-a", prompt_a)], patch)
        assert rebuilt[0][0] == baseline[0][0]
        assert rebuilt[0][1].keys() == baseline[0][1].keys()
        for key in rebuilt[0][1]:
            for actual, expected in zip(rebuilt[0][1][key], baseline[0][1][key]):
                assert torch.equal(actual, expected), f"rebuilt state mismatch at {key}"
        evidence["rebuilt_engine"] = "passed against isolated baseline"
        artifact.write_text(json.dumps(evidence, indent=2))
        del rebuilt_state
    finally:
        rebuilt_engine.engine_core.shutdown()
    del rebuilt_engine, rebuilt
    gc.collect()
    torch.cuda.empty_cache()
    _release_process_caches()

    # Failure injection runs last: it quarantines the worker and leaves device
    # memory that no further engine in this process can reuse.
    failure_engine = start_engine()
    try:
        patch = monkeypatch.context()
        with patch as instrument:
            _, (core, scheduler, runner, active) = run_engine(failure_engine, [], instrument)
        original_layer = runner.model._layer
        layer_calls = []

        def fail_after_gpu_layer(physical, depth, positions, hidden):
            layer_calls.append((physical, depth))
            step = loop_execution.get()
            if step.op is LoopOp.CORE and depth == 0 and physical == 4:
                original_layer(physical, depth, positions, hidden)
                evidence["exception_injected"] = True
                raise RuntimeError("injected execution failure after real GPU layer")
            return original_layer(physical, depth, positions, hidden)

        monkeypatch.setattr(runner.model, "_layer", fail_after_gpu_layer)
        active.clear()
        active.update(request_id="failed", visits=[], states={}, identities=[])
        core.add_request(
            LoopRequest(
                request_id="failed",
                prompt_token_ids=prompt_b,
                sampling_params=SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
                pooling_params=None,
            )
        )
        with pytest.raises(RuntimeError, match="injected execution failure"):
            for _ in range(8):
                outputs, executed = core.step()
                core.post_step(executed)
        assert evidence.get("exception_injected")
        evidence["failed_request_still_scheduled"] = scheduler.has_request("failed")
        evidence["failed_worker_slot_present"] = "failed" in runner.req_states.req_id_to_index
        evidence["failed_inflight_spans"] = scheduler._request_states["failed"].num_in_flight_spans
        core.add_request(
            LoopRequest(
                request_id="after-failure",
                prompt_token_ids=prompt_a,
                sampling_params=SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
                pooling_params=None,
            )
        )
        evidence["post_failure_admission"] = "accepted"
        calls_after_failure = len(layer_calls)
        with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
            core.step()
        assert len(layer_calls) == calls_after_failure
        worker = core.model_executor.driver_worker.worker
        with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
            worker.sample_tokens(None)
        with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
            worker.check_health()
        assert len(layer_calls) == calls_after_failure
        evidence["post_failure_execution"] = (
            "rejected before model execution; engine rebuild required"
        )
        artifact.write_text(json.dumps(evidence, indent=2))
    finally:
        torch.cuda.synchronize()
        failure_engine.engine_core.shutdown()
    monkeypatch.undo()
    del fail_after_gpu_layer
