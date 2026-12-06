from types import SimpleNamespace

import pytest

from vllm_rlt.core.loop_types import LoopLayout, LoopOp


def test_sensenova_layout_uses_fixed_two_passes():
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="sensenova_loop",
            loop_settings={"start": 4, "end": 28, "eval_count": 2, "counts": [2]},
        ),
        hf_text_config=SimpleNamespace(model_type="qwen3_5_text"),
    )
    layout = LoopLayout.from_model_config(config)
    assert layout.num_loops == 2
    assert layout.first_op is LoopOp.PRELUDE
    assert layout.has_coda and not layout.variable_depth and not layout.early_exit
    config.hf_config.loop_settings["counts"] = [1, 2]
    with pytest.raises(ValueError, match="fixed two-pass"):
        LoopLayout.from_model_config(config)


def _worker(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker import gpu_worker, model_runner
    from vllm_rlt.worker.gpu_worker import LoopWorker

    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda", lambda: True)

    parallel = SimpleNamespace(
        data_parallel_size=1,
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="sensenova_loop"), enforce_eager=True
    )
    cache = SimpleNamespace(
        enable_prefix_caching=False,
        cache_dtype="auto",
        kv_cache_memory_bytes=None,
        num_gpu_blocks_override=None,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="float32",
        use_replayssm=False,
    )
    config = SimpleNamespace(
        model_config=model,
        parallel_config=parallel,
        cache_config=cache,
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=1),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        additional_config={},
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=None,
    )
    monkeypatch.setattr(model_runner, "LoopModelRunner", lambda *args: "runner")
    worker = object.__new__(LoopWorker)
    worker.vllm_config = config
    worker.compilation_config = config.compilation_config
    worker.parallel_config = parallel
    worker.device = None
    return worker


def test_sensenova_allows_single_flight_worker(monkeypatch):
    worker = _worker(monkeypatch)
    assert worker._make_model_runner() == "runner"


@pytest.mark.parametrize("failed_method", ["execute_model", "sample_tokens", "execute_dummy_batch"])
def test_sensenova_execution_failure_requires_new_worker(monkeypatch, failed_method):
    worker = _worker(monkeypatch)
    from vllm.v1.worker.gpu_worker import Worker

    calls = []
    failure = RuntimeError("original execution failure")

    def fail(*args):
        calls.append("failed")
        raise failure

    def unexpected(*args):
        calls.append("unexpected")

    for name in ("execute_model", "sample_tokens", "execute_dummy_batch"):
        monkeypatch.setattr(Worker, name, fail if name == failed_method else unexpected)
    arguments = {
        "execute_model": (SimpleNamespace(finished_req_ids=set()),),
        "sample_tokens": (None,),
        "execute_dummy_batch": (),
    }
    with pytest.raises(RuntimeError) as caught:
        getattr(worker, failed_method)(*arguments[failed_method])
    assert caught.value is failure
    for name, args in arguments.items():
        with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
            getattr(worker, name)(*args)
    with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
        worker.check_health()
    assert calls == ["failed"]

    fresh_worker = _worker(monkeypatch)
    for name in arguments:
        monkeypatch.setattr(Worker, name, unexpected)
    fresh_worker.execute_model(SimpleNamespace(finished_req_ids=set()))
    assert calls == ["failed", "unexpected"]

def test_sensenova_waits_for_device_before_reusing_finished_request(monkeypatch):
    import torch
    from vllm.v1.worker.gpu_worker import Worker

    worker = _worker(monkeypatch)
    worker.device = torch.device("cuda:0")
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("sync", device)))
    monkeypatch.setattr(Worker, "execute_model", lambda self, output: calls.append(("execute", output)))
    output = SimpleNamespace(finished_req_ids={"old"}, scheduled_new_reqs=["new"])
    worker.execute_model(output)
    assert calls == [("sync", worker.device), ("execute", output)]


def test_sensenova_synchronization_failure_poisons_worker(monkeypatch):
    import torch
    from vllm.v1.worker.gpu_worker import Worker

    worker = _worker(monkeypatch)
    worker.device = torch.device("cuda:0")
    calls = []

    def fail(device):
        raise RuntimeError("device synchronization failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(Worker, "execute_model", lambda self, output: calls.append(output))
    with pytest.raises(RuntimeError, match="device synchronization failed"):
        worker.execute_model(SimpleNamespace(finished_req_ids={"old"}))
    with pytest.raises(RuntimeError, match="destroy and rebuild.*engine"):
        worker.execute_model(SimpleNamespace(finished_req_ids=set()))
    assert not calls


def test_sensenova_rejects_effective_graph_mode_even_with_eager_model(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    worker = _worker(monkeypatch)
    worker.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    with pytest.raises(ValueError, match="CUDA graphs"):
        worker._make_model_runner()


def test_sensenova_rejects_multiple_active_sequences(monkeypatch):
    worker = _worker(monkeypatch)
    worker.vllm_config.scheduler_config.max_num_active_seqs = 2
    with pytest.raises(ValueError, match="active"):
        worker._make_model_runner()


def test_sensenova_rejects_async_scheduler_even_when_flag_is_false(monkeypatch):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    worker = _worker(monkeypatch)
    worker.vllm_config.scheduler_config.scheduler_cls = LoopAsyncScheduler
    with pytest.raises(ValueError, match="synchronous loop scheduler"):
        worker._make_model_runner()
    worker.vllm_config.scheduler_config.scheduler_cls = LoopScheduler
    assert worker._make_model_runner() == "runner"


@pytest.mark.parametrize(
    "section,field,value,error",
    [
        ("model_config", "enforce_eager", False, "CUDA graphs"),
        ("scheduler_config", "max_num_seqs", 2, "max_num_seqs"),
        ("scheduler_config", "async_scheduling", True, "asynchronous"),
        ("parallel_config", "tensor_parallel_size", 2, "parallel"),
        ("parallel_config", "use_ubatching", True, "microbatched"),
        ("cache_config", "enable_prefix_caching", True, "prefix"),
        ("cache_config", "cache_dtype", "fp8", "KV cache"),
        ("cache_config", "kv_cache_memory_bytes", 1024, "explicit KV cache"),
        ("cache_config", "num_gpu_blocks_override", 1, "explicit KV cache"),
        ("cache_config", "mamba_ssm_cache_dtype", "auto", "float32"),
        ("cache_config", "use_replayssm", True, "ReplaySSM"),
    ],
)
def test_sensenova_rejects_unsupported_runtime_modes(monkeypatch, section, field, value, error):
    worker = _worker(monkeypatch)
    setattr(getattr(worker.vllm_config, section), field, value)
    with pytest.raises(ValueError, match=error):
        worker._make_model_runner()
