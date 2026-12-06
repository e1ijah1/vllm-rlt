import copy
import hashlib
import importlib.util
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


@pytest.fixture
def official(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("transformers")
    path = os.environ.get("SENSENOVA_MODEL")
    if path is None:
        pytest.skip("set SENSENOVA_MODEL to use the verified official implementation")
    source = Path(path) / "modeling_sensenova_loop.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b"
    )
    spec = importlib.util.spec_from_file_location("sensenova_tiny_official", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        function = getattr(module.hf, name)
        monkeypatch.setattr(module.hf, name, getattr(function, "__wrapped__", function))
    return module


class _LinearAttention(nn.Module):
    def __init__(self, source, visits):
        super().__init__()
        self.source = copy.deepcopy(source)
        self.visits = visits

    def forward(self, hidden):
        output = self.source(hidden.unsqueeze(0), cache_params=None, attention_mask=None).squeeze(0)
        self.visits.append(output.detach().clone())
        return output


class _FullAttention(nn.Module):
    def __init__(self, source, rotary, visits):
        super().__init__()
        self.source = copy.deepcopy(source)
        self.rotary = rotary
        self.visits = visits

    def forward(self, *, positions, hidden_states):
        hidden = hidden_states.unsqueeze(0)
        position_ids = positions.view(1, 1, -1).expand(3, 1, -1)
        position_embeddings = self.rotary(hidden, position_ids)
        length = len(positions)
        mask = torch.full((1, 1, length, length), float("-inf")).triu(1)
        output, _ = self.source(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=mask,
            past_key_values=None,
        )
        self.visits.append(output.squeeze(0).detach().clone())
        return output.squeeze(0)


def _wrapped_layer(source, rotary, settings, visits):
    from vllm_rlt.models.sensenova_loop.ops import MHCRouter

    layer = nn.Module()
    layer.layer_type = source.block_type
    layer.input_layernorm = copy.deepcopy(source.input_layernorm)
    layer.post_attention_layernorm = copy.deepcopy(source.post_attention_layernorm)
    layer.mlp = copy.deepcopy(source.mlp)
    if layer.layer_type == "linear_attention":
        layer.linear_attn = _LinearAttention(source.linear_attn, visits)
    else:
        layer.self_attn = _FullAttention(source.self_attn, rotary, visits)
    if hasattr(source, "mhc_attn"):
        for name in ("mhc_attn", "mhc_ffn"):
            router = MHCRouter(source.input_layernorm.weight.numel(), settings)
            router.load_state_dict(getattr(source, name).state_dict())
            setattr(layer, name, router)
    return layer


@pytest.mark.parametrize("length", [1, 5])
def test_tiny_official_and_rlt_phase_outputs_match(official, length):
    from vllm_rlt.models.sensenova_loop.model import LoopSenseNovaForConditionalGeneration
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    torch.manual_seed(42)
    settings = {
        "start": 1,
        "end": 3,
        "streams": 2,
        "iterations": 3,
        "fixed_identity": False,
        "pre_scale": 1.25,
    }
    config = official.SenseNovaLoopConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
            ],
            "max_position_embeddings": 32,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
        loop_settings={"start": 1, "end": 3, "counts": [2], "eval_count": 2},
        mhc=settings,
    )
    config.text_config._attn_implementation = "eager"
    reference = official.hf.Qwen3_5TextModel(config.text_config).eval()
    official._configure_text_model(reference, config)
    with torch.no_grad():
        for layer in reference.layers[1:3]:
            for router in (layer.mhc_attn, layer.mhc_ffn):
                router.weight.normal_(std=0.1)
                router.bias.normal_(std=0.1)

    adapter = LoopSenseNovaForConditionalGeneration.__new__(LoopSenseNovaForConditionalGeneration)
    nn.Module.__init__(adapter)
    adapter.model = nn.Module()
    rotary = official.hf.Qwen3_5TextRotaryEmbedding(config.text_config)
    actual_mixers = []
    adapter.model.layers = nn.ModuleList(
        _wrapped_layer(layer, rotary, settings, actual_mixers) for layer in reference.layers
    )
    adapter.model.pass_layers = nn.ModuleList(
        _wrapped_layer(layer, rotary, settings, actual_mixers) for layer in reference.layers[1:3]
    )
    adapter.model.norm = copy.deepcopy(reference.norm)
    adapter._start, adapter._end, adapter._physical_count = 1, 3, 4
    adapter._mhc = settings
    adapter.eval()

    inputs = torch.randn(1, length, 16)
    positions = torch.arange(length)
    visits = []
    expected_mixers = []
    hooks = []
    for layer in reference.layers:
        hooks.append(
            layer.register_forward_hook(lambda _m, _a, output: visits.append(output.detach()))
        )
        mixer = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
        hooks.append(
            mixer.register_forward_hook(
                lambda _m, _a, output: expected_mixers.append(
                    (output[0] if isinstance(output, tuple) else output).detach().squeeze(0).clone()
                )
            )
        )
    with torch.no_grad():
        expected = reference(inputs_embeds=inputs, use_cache=False).last_hidden_state.squeeze(0)
    for hook in hooks:
        hook.remove()
    assert len(visits) == 6

    states = {}
    span = LoopSpan("tiny", 0, length, 0, prefill=True)
    stages = [
        (LoopOp.PRELUDE, span, visits[0].squeeze(0)),
        (LoopOp.CORE, span, visits[2].squeeze(0)),
        (LoopOp.CORE, replace(span, depth=1, last_core=True), visits[4].squeeze(0)),
        (LoopOp.CODA, replace(span, depth=1), expected),
    ]
    with torch.no_grad():
        for op, current, target in stages:
            step = LoopExecution(op, (current,), states, {})
            step.ordered_spans = (current,)
            token = loop_execution.set(step)
            try:
                actual = adapter(
                    None,
                    positions,
                    inputs_embeds=inputs.squeeze(0) if op is LoopOp.PRELUDE else None,
                )
            finally:
                loop_execution.reset(token)
            assert torch.isfinite(actual).all() and torch.isfinite(target).all()
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-4)
    assert states == {}
    assert len(actual_mixers) == len(expected_mixers) == 6
    for actual, expected_mixer in zip(actual_mixers, expected_mixers):
        assert torch.isfinite(actual).all() and torch.isfinite(expected_mixer).all()
        torch.testing.assert_close(actual, expected_mixer, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("chunks", [(5,), (1, 1, 1, 1, 1), (2, 3)])
def test_tiny_official_visit_states_match_adapter_chunks(official, chunks):
    from transformers.cache_utils import DynamicCache

    from vllm_rlt.models.sensenova_loop.model import LoopSenseNovaForConditionalGeneration
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    torch.manual_seed(73)
    settings = {
        "start": 1,
        "end": 3,
        "streams": 2,
        "iterations": 3,
        "fixed_identity": False,
        "pre_scale": 1.25,
    }
    config = official.SenseNovaLoopConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
            ],
            "max_position_embeddings": 32,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
        loop_settings={"start": 1, "end": 3, "counts": [2], "eval_count": 2},
        mhc=settings,
    )
    config.text_config._attn_implementation = "eager"
    reference = official.hf.Qwen3_5TextModel(config.text_config).eval()
    official._configure_text_model(reference, config)
    with torch.no_grad():
        for layer in reference.layers[1:3]:
            for router in (layer.mhc_attn, layer.mhc_ffn):
                router.weight.normal_(std=0.1)
                router.bias.normal_(std=0.1)

    cache = DynamicCache(config=reference._loop_cache_config)
    rotary = official.hf.Qwen3_5TextRotaryEmbedding(config.text_config)

    class CachedLinear(nn.Module):
        def __init__(self, source, physical, visit):
            super().__init__()
            self.source = copy.deepcopy(source)
            self.cache = official._VisitCache(cache, physical, visit)

        def forward(self, hidden):
            return self.source(
                hidden.unsqueeze(0), cache_params=self.cache, attention_mask=None
            ).squeeze(0)

    class CachedFull(nn.Module):
        def __init__(self, source, physical, visit):
            super().__init__()
            self.source = copy.deepcopy(source)
            self.cache = official._VisitCache(cache, physical, visit)

        def forward(self, *, positions, hidden_states):
            hidden = hidden_states.unsqueeze(0)
            position_ids = positions.view(1, 1, -1).expand(3, 1, -1)
            embeddings = rotary(hidden, position_ids)
            keys = torch.arange(int(positions[-1]) + 1)
            mask = torch.zeros(1, 1, len(positions), len(keys))
            mask.masked_fill_(keys[None, :] > positions[:, None], float("-inf"))
            output, _ = self.source(
                hidden,
                position_embeddings=embeddings,
                attention_mask=mask,
                past_key_values=self.cache,
            )
            return output.squeeze(0)

    def wrapped(physical, visit):
        layer = _wrapped_layer(reference.layers[physical], rotary, settings, [])
        source = reference.layers[physical]
        if source.block_type == "linear_attention":
            layer.linear_attn = CachedLinear(source.linear_attn, physical, visit)
        else:
            layer.self_attn = CachedFull(source.self_attn, physical, visit)
        return layer

    adapter = LoopSenseNovaForConditionalGeneration.__new__(LoopSenseNovaForConditionalGeneration)
    nn.Module.__init__(adapter)
    adapter.model = nn.Module()
    adapter.model.layers = nn.ModuleList(wrapped(p, v) for p, v in enumerate((0, 1, 2, 5)))
    adapter.model.pass_layers = nn.ModuleList((wrapped(1, 3), wrapped(2, 4)))
    adapter.model.norm = copy.deepcopy(reference.norm)
    adapter._start, adapter._end, adapter._physical_count = 1, 3, 4
    adapter._mhc = settings
    adapter.eval()

    inputs = torch.randn(1, sum(chunks), 16)
    reference_cache = None
    states = {}
    start = 0
    with torch.no_grad():
        for count in chunks:
            end = start + count
            positions = torch.arange(start, end)
            expected = reference(
                inputs_embeds=inputs[:, start:end],
                past_key_values=reference_cache,
                use_cache=True,
            )
            reference_cache = expected.past_key_values
            full = reference(inputs_embeds=inputs[:, :end], use_cache=True)
            torch.testing.assert_close(
                expected.last_hidden_state,
                full.last_hidden_state[:, start:end],
                atol=1e-5,
                rtol=1e-4,
            )
            span = LoopSpan("tiny", start, count, 0, prefill=True)
            for op, current in (
                (LoopOp.PRELUDE, span),
                (LoopOp.CORE, span),
                (LoopOp.CORE, replace(span, depth=1, last_core=True)),
                (LoopOp.CODA, replace(span, depth=1)),
            ):
                step = LoopExecution(op, (current,), states, {})
                step.ordered_spans = (current,)
                token = loop_execution.set(step)
                try:
                    actual = adapter(
                        None,
                        positions,
                        inputs_embeds=inputs[0, start:end] if op is LoopOp.PRELUDE else None,
                    )
                finally:
                    loop_execution.reset(token)
            torch.testing.assert_close(
                actual, expected.last_hidden_state.squeeze(0), atol=1e-5, rtol=1e-4
            )
            assert states == {}
            assert len(reference_cache.layers) == len(cache.layers) == 6
            for visit, (expected_layer, actual_layer) in enumerate(
                zip(reference_cache.layers, cache.layers)
            ):
                fields = (
                    ("keys", "values") if visit in (2, 4) else ("conv_states", "recurrent_states")
                )
                for field in fields:
                    expected_state = getattr(expected_layer, field)
                    actual_state = getattr(actual_layer, field)
                    full_state = getattr(full.past_key_values.layers[visit], field)
                    if field.endswith("states"):
                        expected_state, actual_state, full_state = (
                            expected_state[0],
                            actual_state[0],
                            full_state[0],
                        )
                    assert expected_state is not None and actual_state is not None
                    assert (
                        torch.isfinite(expected_state).all() and torch.isfinite(actual_state).all()
                    )
                    torch.testing.assert_close(actual_state, expected_state, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(expected_state, full_state, atol=1e-5, rtol=1e-4)
            for field in ("conv_states", "recurrent_states"):
                first, second = (getattr(cache.layers[v], field)[0] for v in (1, 3))
                assert first.data_ptr() != second.data_ptr()
            for field in ("keys", "values"):
                first, second = (getattr(cache.layers[v], field) for v in (2, 4))
                assert first.data_ptr() != second.data_ptr()
            start = end
