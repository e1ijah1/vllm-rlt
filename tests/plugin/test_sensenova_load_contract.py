import pytest
import torch
from torch import nn


@pytest.fixture
def model():
    pytest.importorskip("vllm")
    from vllm_rlt.models.sensenova_loop.model import LoopSenseNovaForConditionalGeneration

    model = LoopSenseNovaForConditionalGeneration.__new__(LoopSenseNovaForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    layer = model.model.layers[0]
    layer.linear_attn = nn.Module()
    layer.linear_attn.A_log = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    layer.mhc_attn = nn.Linear(2, 2, bias=False, dtype=torch.float32)
    model.model.pass_layers = nn.ModuleList([nn.Module()])
    model.model.pass_layers[0].mhc_attn = layer.mhc_attn
    model.lm_head = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    return model


@pytest.fixture
def single_rank_parameters(monkeypatch):
    import vllm.model_executor.parameter as parameter

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)


def checkpoint():
    return [
        ("model.language_model.layers.0.linear_attn.A_log", torch.tensor([1.003, -0.501])),
        (
            "model.language_model.layers.0.mhc_attn.weight",
            torch.tensor([[1.003, 2.007], [3.011, 4.013]]),
        ),
        ("lm_head.weight", torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)),
    ]


def test_load_weights_maps_values_and_preserves_shared_router(model):
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    weights = checkpoint()
    router = model.model.layers[0].mhc_attn.weight
    loaded = model.load_weights(iter(weights))
    assert "model.layers.0.mhc_attn.weight" in loaded
    assert "lm_head.weight" in loaded
    assert model.model.pass_layers[0].mhc_attn.weight is router
    assert router.dtype == torch.float32
    torch.testing.assert_close(router, weights[1][1], rtol=0, atol=0)
    torch.testing.assert_close(model.lm_head.weight, weights[2][1], rtol=0, atol=0)
    DefaultModelLoader.__new__(DefaultModelLoader).track_weights_loading(model, loaded)


@pytest.mark.parametrize(
    "name",
    [
        "lm_head.weight",
        "model.visual.patch.weight",
        "model.language_model.loop_gate.logits",
    ],
)
def test_load_weights_rejects_duplicate_keys_even_when_ignored(model, name):
    tensor = torch.ones((2, 2), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Duplicate SenseNova checkpoint tensor"):
        model.load_weights(iter([(name, tensor), (name, tensor)]))


@pytest.mark.parametrize(
    "name",
    [
        "foreign.weight",
        "model.language_model.loop_gate.extra",
        "model.language_model.layers.0.nonexistent.weight",
    ],
)
def test_load_weights_rejects_unexpected_tensors(model, name):
    with pytest.raises((ValueError, KeyError)):
        model.load_weights(iter([(name, torch.ones(2))]))


@pytest.mark.parametrize(
    "name",
    [
        "model.language_model.layers.0.linear_attn.unknown.bias",
        "model.language_model.layers.0.rotary_emb.inv_freq",
        "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
        "model.language_model.pass_layers.0.mhc_attn.weight",
    ],
)
def test_load_weights_rejects_implicitly_ignored_or_alias_text_tensors(model, name):
    with pytest.raises(ValueError, match="Unexpected SenseNova text tensor"):
        model.load_weights(iter(checkpoint() + [(name, torch.ones(2))]))


def test_load_weights_rejects_wrong_shape(model):
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        model.load_weights(iter([("lm_head.weight", torch.ones(3, 2))]))


def test_default_loader_rejects_incomplete_checkpoint(model):
    with pytest.raises(ValueError, match="lm_head.weight"):
        model.load_weights(iter(checkpoint()[:-1]))


@pytest.mark.parametrize("missing", [None, "gate", "up", "all"])
def test_default_loader_checks_packed_gate_shards(model, single_rank_parameters, missing):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.model_executor.models.utils import AutoWeightsLoader

    layer = model.model.layers[0]
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = MergedColumnParallelLinear(2, [2, 2], bias=False, disable_tp=True)
    model.model.load_weights = lambda weights: AutoWeightsLoader(model.model).load_weights(
        weights, mapper=Qwen3_5Model.hf_to_vllm_mapper
    )
    weights = checkpoint() + [
        (f"model.language_model.layers.0.mlp.{name}_proj.weight", torch.ones(2, 2))
        for name in ("gate", "up")
        if missing not in (name, "all")
    ]
    if missing is None:
        loaded = model.load_weights(iter(weights))
        DefaultModelLoader.__new__(DefaultModelLoader).track_weights_loading(model, loaded)
    else:
        with pytest.raises(ValueError, match="gate_up_proj"):
            model.load_weights(iter(weights))


@pytest.mark.parametrize("missing", [None, "q", "k", "v", "all"])
def test_default_loader_checks_packed_attention_shards(model, single_rank_parameters, missing):
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.model_executor.models.utils import AutoWeightsLoader

    layer = model.model.layers[0]
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(2, 2, 1, bias=False, disable_tp=True)
    model.model.load_weights = lambda weights: AutoWeightsLoader(model.model).load_weights(
        weights, mapper=Qwen3_5Model.hf_to_vllm_mapper
    )
    weights = checkpoint() + [
        (f"model.language_model.layers.0.self_attn.{name}_proj.weight", torch.ones(2, 2))
        for name in ("q", "k", "v")
        if missing not in (name, "all")
    ]
    if missing is None:
        loaded = model.load_weights(iter(weights))
        DefaultModelLoader.__new__(DefaultModelLoader).track_weights_loading(model, loaded)
    else:
        with pytest.raises(ValueError, match="qkv_proj"):
            model.load_weights(iter(weights))


@pytest.mark.parametrize("projection", ["qkvz", "ba"])
@pytest.mark.parametrize("missing", [None, "first", "second", "all"])
def test_default_loader_checks_gdn_projection_shards(
    model, single_rank_parameters, projection, missing
):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.model_executor.models.utils import AutoWeightsLoader

    layer = model.model.layers[0].linear_attn
    if projection == "qkvz":
        names, output_sizes, shape = ("qkv", "z"), [2, 2, 2, 2], (6, 2)
    else:
        names, output_sizes, shape = ("b", "a"), [2, 2], (2, 2)
    setattr(
        layer,
        f"in_proj_{projection}",
        MergedColumnParallelLinear(2, output_sizes, bias=False, disable_tp=True),
    )
    model.model.load_weights = lambda weights: AutoWeightsLoader(model.model).load_weights(
        weights, mapper=Qwen3_5Model.hf_to_vllm_mapper
    )
    weights = checkpoint()
    for index, name in enumerate(names):
        if missing not in ("all", ("first", "second")[index]):
            weights.append(
                (
                    f"model.language_model.layers.0.linear_attn.in_proj_{name}.weight",
                    torch.ones(shape if index == 0 else (2, 2)),
                )
            )
    if missing is None:
        loaded = model.load_weights(iter(weights))
        DefaultModelLoader.__new__(DefaultModelLoader).track_weights_loading(model, loaded)
    else:
        with pytest.raises(ValueError, match=f"in_proj_{projection}"):
            model.load_weights(iter(weights))


def test_default_loader_rejects_missing_unpacked_projection(model, single_rank_parameters):
    from vllm.model_executor.layers.linear import RowParallelLinear

    model.model.layers[0].linear_attn.out_proj = RowParallelLinear(
        2, 2, bias=False, disable_tp=True
    )
    with pytest.raises(ValueError, match="out_proj.weight"):
        model.load_weights(iter(checkpoint()))


def test_load_weights_matches_official_bfloat16_parameter_rounding(model):
    weights = checkpoint()
    model.load_weights(iter(weights))
    actual = model.model.layers[0].linear_attn.A_log
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, weights[0][1].bfloat16().float(), rtol=0, atol=0)
