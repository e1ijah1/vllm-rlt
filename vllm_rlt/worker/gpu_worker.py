"""Use the upstream worker lifecycle with the loop model runner."""

from copy import copy

from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker


class LoopWorker(Worker):
    def _check_execution_health(self):
        if getattr(self, "_execution_failed", False):
            raise RuntimeError(
                "SenseNova worker execution failed; destroy and rebuild the engine before reuse"
            )

    def _execute_guarded(self, method, *args, **kwargs):
        self._check_execution_health()
        try:
            return method(*args, **kwargs)
        except BaseException:
            if (
                getattr(self.vllm_config.model_config.hf_config, "model_type", None)
                == "sensenova_loop"
            ):
                self._execution_failed = True
            raise

    def execute_model(self, scheduler_output):
        def execute():
            if (
                getattr(self.vllm_config.model_config.hf_config, "model_type", None)
                == "sensenova_loop"
                and scheduler_output.finished_req_ids
            ):
                # Intermediate receipts can precede GPU completion. A later plan
                # may reuse the finished request's KV/GDN storage on any stream.
                import torch

                torch.cuda.synchronize(self.device)
            return super(LoopWorker, self).execute_model(scheduler_output)

        return self._execute_guarded(execute)

    def sample_tokens(self, grammar_output):
        return self._execute_guarded(super().sample_tokens, grammar_output)

    def execute_dummy_batch(self):
        return self._execute_guarded(super().execute_dummy_batch)

    def check_health(self):
        self._check_execution_health()
        return super().check_health()

    def _make_model_runner(self):
        from vllm_rlt.worker.model_runner import LoopModelRunner

        parallel = self.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")

        hf_config = self.vllm_config.model_config.hf_config
        if getattr(hf_config, "model_type", None) == "sensenova_loop":
            config = self.vllm_config
            cache = config.cache_config
            scheduler = config.scheduler_config
            unsupported = []
            from vllm_rlt.core.scheduler import LoopScheduler

            scheduler_cls = getattr(scheduler, "scheduler_cls", None)
            if scheduler_cls is not None and scheduler_cls not in (
                LoopScheduler,
                "vllm_rlt.core.scheduler.LoopScheduler",
            ):
                unsupported.append("anything other than the synchronous loop scheduler")
            if not current_platform.is_cuda():
                unsupported.append("non-CUDA platforms")
            if not config.model_config.enforce_eager or config.compilation_config.cudagraph_mode not in (
                None,
                CUDAGraphMode.NONE,
            ):
                unsupported.append("CUDA graphs or compilation")
            if scheduler.async_scheduling:
                unsupported.append("asynchronous scheduling")
            if scheduler.max_num_seqs != 1:
                unsupported.append("max_num_seqs other than 1")
            if (getattr(scheduler, "max_num_active_seqs", None) or scheduler.max_num_seqs) != 1:
                unsupported.append("more than one active sequence")
            if (
                any(
                    size != 1
                    for size in (
                        parallel.tensor_parallel_size,
                        parallel.pipeline_parallel_size,
                        parallel.data_parallel_size,
                        parallel.prefill_context_parallel_size,
                        parallel.decode_context_parallel_size,
                    )
                )
                or parallel.use_ubatching
            ):
                unsupported.append("parallel or microbatched execution")
            if cache.enable_prefix_caching:
                unsupported.append("prefix caching")
            if cache.cache_dtype not in ("auto", "bfloat16"):
                unsupported.append("non-BF16 KV cache")
            if cache.kv_cache_memory_bytes is not None or cache.num_gpu_blocks_override is not None:
                unsupported.append("explicit KV cache capacity")
            if cache.mamba_cache_dtype not in ("auto", "bfloat16"):
                unsupported.append("non-BF16 GDN convolution cache")
            if cache.mamba_ssm_cache_dtype != "float32":
                unsupported.append("GDN recurrent cache without float32")
            if cache.use_replayssm:
                unsupported.append("ReplaySSM")
            if config.speculative_config is not None or config.additional_config.get(
                "rlt_self_speculation", False
            ):
                unsupported.append("speculative decoding")
            if config.kv_transfer_config is not None:
                unsupported.append("KV transfer")
            if config.lora_config is not None or config.quant_config is not None:
                unsupported.append("LoRA or quantization")
            if unsupported:
                raise ValueError("SenseNova RLT does not support: " + ", ".join(unsupported))

        # UniProc shares the engine config with its worker. Keep the selected
        # loop graph mode available to the scheduler when disabling native graphs.
        worker_config = copy(self.vllm_config)
        graph_config = copy(worker_config.compilation_config)
        graph_mode = graph_config.cudagraph_mode
        graph_config.cudagraph_mode = CUDAGraphMode.NONE
        worker_config.compilation_config = graph_config
        self.vllm_config = worker_config
        self.compilation_config = graph_config
        with set_current_vllm_config(worker_config):
            return LoopModelRunner(worker_config, self.device, graph_mode)
