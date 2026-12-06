"""SenseNova Loop's physical layers executed with one cache per visit.

The hybrid cache and the ordering of operations are owned by the vLLM/RLT
runtime. Synchronous batches contain at most one span per request and depth.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5Model,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.sensenova_loop.gated_norm import SenseNovaGatedRMSNorm
from vllm_rlt.models.sensenova_loop.ops import MHCRouter, enter, execution_plan, leave
from vllm_rlt.worker.loop_execution import loop_execution


def _share_parameters_and_buffers(target: nn.Module, source: nn.Module) -> None:
    """Share weights, but not the cache identity or runtime fields of a visit."""
    for name, _ in target.named_parameters():
        parent, _, leaf = name.rpartition(".")
        setattr(target.get_submodule(parent), leaf, source.get_parameter(name))
    for name, _ in target.named_buffers():
        parent, _, leaf = name.rpartition(".")
        setattr(target.get_submodule(parent), leaf, source.get_buffer(name))


@dataclass(slots=True)
class _SenseNovaHandoff:
    hidden: torch.Tensor
    next_op: LoopOp
    next_depth: int
    token_count: int


class LoopSenseNovaForConditionalGeneration(Qwen3_5ForCausalLM):
    rlt_loop_ops = True

    @staticmethod
    def get_model_state_cls():
        return MambaHybridModelState

    def __init__(self, *, vllm_config, prefix=""):
        from vllm_rlt.worker.gpu_worker import LoopWorker

        if (
            vllm_config.parallel_config.worker_cls != "vllm_rlt.worker.gpu_worker.LoopWorker"
            and vllm_config.parallel_config.worker_cls is not LoopWorker
        ):
            raise ValueError("SenseNova loop adapter requires the RLT loop worker")
        raw = vllm_config.model_config.hf_config.to_dict()
        plan = execution_plan(raw)
        loop = raw["loop_settings"]
        if loop["eval_count"] != 2:
            raise ValueError("SenseNova RLT requires exactly two loop passes")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("SenseNova RLT requires BF16 model weights")
        if vllm_config.cache_config.mamba_ssm_cache_dtype != "float32":
            raise ValueError("SenseNova RLT requires FP32 GDN recurrent cache")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._plan = plan
        self._start = loop["start"]
        self._end = loop["end"]
        self._mhc = raw.get("mhc")
        self._physical_count = len(self.model.layers)
        for layer in self.model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.norm = SenseNovaGatedRMSNorm(layer.linear_attn.norm)
        if self._mhc is not None:
            for physical in range(self._mhc["start"], self._mhc["end"]):
                layer = self.model.layers[physical]
                layer.mhc_attn = MHCRouter(self.config.hidden_size, self._mhc)
                layer.mhc_ffn = MHCRouter(self.config.hidden_size, self._mhc)

        # GDN custom ops resolve the layer by its registered static prefix.
        # Construct only duplicate visit modules on meta, then alias their
        # parameters and buffers to the physical layer without allocating a
        # second copy of the checkpoint. Cache bindings remain independent.
        self.model.pass_layers = nn.ModuleList()
        for physical in range(self._start, self._end):
            layer = self.model.layers[physical]
            visit_index = self._physical_count + physical - self._start
            visit_prefix = maybe_prefix(prefix, f"model.pass_layers.{visit_index}")
            with torch.device("meta"):
                duplicate = Qwen3_5DecoderLayer(
                    vllm_config, layer_type=self.config.layer_types[physical], prefix=visit_prefix
                )
            if duplicate.layer_type == "linear_attention":
                duplicate.linear_attn.norm = SenseNovaGatedRMSNorm(duplicate.linear_attn.norm)
            _share_parameters_and_buffers(duplicate, layer)
            self.model.pass_layers.append(duplicate)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Ignore the visual tower and unused training gate for text inference.
        mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.loop_gate.logits": None,
                "model.language_model.": "model.",
                "model.visual.": None,
                "mtp.": None,
            }
        )
        # AutoWeightsLoader silently drops unknown biases and rotary tensors.
        # Check text names against the actual model after Qwen's packed mapping,
        # rather than allowing those generic compatibility rules to hide errors.
        text_parameters = dict(self.model.named_parameters())

        def checkpoint_weights():
            seen = set()
            for name, tensor in weights:
                if name in seen:
                    raise ValueError(f"Duplicate SenseNova checkpoint tensor: {name}")
                seen.add(name)
                if name.startswith("model.language_model.loop_gate.") and name != (
                    "model.language_model.loop_gate.logits"
                ):
                    raise ValueError(f"Unexpected SenseNova loop gate tensor: {name}")
                if not (
                    name.startswith(("model.language_model.", "model.visual.", "mtp."))
                    or name == "lm_head.weight"
                ):
                    raise ValueError(f"Unexpected SenseNova checkpoint tensor: {name}")
                if name.startswith("model.language_model.") and name != (
                    "model.language_model.loop_gate.logits"
                ):
                    text_name = name.removeprefix("model.language_model.")
                    mapped = Qwen3_5Model.hf_to_vllm_mapper.map_name(text_name)
                    if (
                        text_name.startswith("pass_layers.")
                        or any(part in {"qkv_proj", "gate_up_proj", "in_proj_qkvz", "in_proj_ba"}
                               for part in text_name.split("."))
                        or mapped not in text_parameters
                    ):
                        raise ValueError(f"Unexpected SenseNova text tensor: {name}")
                # HF rounds these to BF16 before the FP32 recurrence. vLLM
                # stores A_log in FP32, so reproduce rounding at load time.
                if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
                    tensor = tensor.to(torch.bfloat16)
                yield name, tensor

        loaded = AutoWeightsLoader(self).load_weights(checkpoint_weights(), mapper=mapper)
        missing = {name for name, _ in self.named_parameters()} - loaded
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{shard}" for shard in module.pop_missing_shards())
        if missing:
            raise ValueError(
                f"SenseNova checkpoint is missing required parameters: {sorted(missing)}"
            )
        return loaded

    def _layer(self, physical: int, depth: int, positions: torch.Tensor, hidden: torch.Tensor):
        layer = self.model.layers[physical]
        visit = self.model.pass_layers[physical - self._start] if depth else layer
        routed = self._mhc is not None and self._mhc["start"] <= physical < self._mhc["end"]
        if routed:
            residual = enter(hidden, physical, self._mhc)
            branch, post, mix = layer.mhc_attn(residual)
            branch = layer.input_layernorm(branch)
        else:
            residual = hidden
            branch = layer.input_layernorm(hidden)
        if layer.layer_type == "linear_attention":
            branch = visit.linear_attn(branch)
        else:
            branch = visit.self_attn(positions=positions, hidden_states=branch)
        if routed:
            residual = MHCRouter.merge(residual, branch, post, mix)
            branch, post, mix = layer.mhc_ffn(residual)
            branch = layer.mlp(layer.post_attention_layernorm(branch))
            return leave(MHCRouter.merge(residual, branch, post, mix), physical, self._mhc)
        hidden = residual + branch
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    def _run(self, hidden, positions, first, last, depth=0):
        for physical in range(first, last):
            hidden = self._layer(physical, depth, positions, hidden)
        return hidden

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
    ):
        if intermediate_tensors is not None:
            raise ValueError("SenseNova RLT does not support pipeline parallelism")
        step = loop_execution.get()
        if step is None:
            # vLLM memory profiling has no loop scheduler. Execute every visit
            # so all hybrid attention layers participate in the profile.
            hidden = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            hidden = self._run(hidden, positions, 0, self._end)
            hidden = self._run(hidden, positions, self._start, self._end, 1)
            hidden = self._run(hidden, positions, self._end, self._physical_count)
            return self.model.norm(hidden)
        spans = step.ordered_spans
        if not spans or step.merged_core or step.merged_block_l1 or step.compact_core:
            raise RuntimeError("SenseNova RLT requires an unmerged batch of request spans")
        if step.packed_core or step.explicit_positions:
            raise RuntimeError("SenseNova RLT does not support packed or explicit-position batches")
        if len({span.request_id for span in spans}) != len(spans):
            raise RuntimeError("SenseNova RLT requires at most one span per request in a batch")
        if any(
            span.propose_draft or span.draft_coda or span.coda_remainder or span.check_exit
            or span.block_start is not None or span.input_token is not None
            for span in spans
        ):
            raise RuntimeError("SenseNova RLT does not support speculative or partial stages")
        if step.op is LoopOp.CORE and len({span.depth for span in spans}) != 1:
            raise RuntimeError("SenseNova core batches must have one loop depth")
        if step.op not in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA):
            raise RuntimeError(f"Unsupported SenseNova loop operation: {step.op}")
        if step.op is LoopOp.CORE and any(
            span.depth not in (0, 1) or span.last_core != (span.depth == 1)
            for span in spans
        ):
            raise RuntimeError("SenseNova requires two ordered core visits")
        token_count = sum(span.token_count for span in spans)
        position_tokens = positions.shape[-1]
        if position_tokens != token_count or (
            inputs_embeds is not None and inputs_embeds.shape[0] != token_count
        ) or (input_ids is not None and input_ids.shape[0] != token_count):
            raise RuntimeError("SenseNova batch tensor layout does not match its spans")

        handoffs = []
        for span in spans:
            states = step.states_by_request.get(span.request_id, {})
            if step.op is LoopOp.PRELUDE:
                if states:
                    raise RuntimeError("SenseNova request already has an active span")
            else:
                handoff = states.get(span.token_start)
                if not isinstance(handoff, _SenseNovaHandoff) or (
                    handoff.next_op != step.op
                    or handoff.next_depth != span.depth
                    or handoff.token_count != span.token_count
                ):
                    raise RuntimeError("SenseNova stage or token range is out of order")
                handoffs.append(handoff.hidden)

        if step.op is LoopOp.PRELUDE:
            hidden = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            hidden = self._run(hidden, positions, 0, self._start)
            next_op, next_depth = LoopOp.CORE, 0
        else:
            hidden = handoffs[0] if len(handoffs) == 1 else torch.cat(handoffs, dim=0)
            if step.op is LoopOp.CORE:
                depth = spans[0].depth
                hidden = self._run(hidden, positions, self._start, self._end, depth)
                next_op = LoopOp.CODA if depth == 1 else LoopOp.CORE
                next_depth = depth if depth == 1 else depth + 1
            else:
                hidden = self._run(hidden, positions, self._end, self._physical_count)
                hidden = self.model.norm(hidden)

        offset = 0
        for span in spans:
            states = step.states_by_request.setdefault(span.request_id, {})
            if step.op is LoopOp.CODA:
                del states[span.token_start]
                if not states:
                    del step.states_by_request[span.request_id]
            else:
                end = offset + span.token_count
                # Each request owns its allocation: surviving handoffs cannot pin
                # another request's full batch or alias a reused batch buffer.
                part = hidden if len(spans) == 1 else hidden[offset:end].clone()
                states[span.token_start] = _SenseNovaHandoff(
                    part, next_op, next_depth, span.token_count
                )
                offset = end
        return hidden
