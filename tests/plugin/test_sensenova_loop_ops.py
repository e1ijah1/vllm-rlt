import copy
import math
from collections import UserDict

import pytest
import torch
from torch import nn

from vllm_rlt.models.sensenova_loop.ops import MHCRouter, enter, execution_plan, leave


def _config():
    return {
        "text_config": {
            "num_hidden_layers": 32,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
            * 8,
        },
        "loop_settings": {"start": 4, "end": 28, "eval_count": 2, "counts": [2]},
        "mhc": {"start": 4, "end": 28, "streams": 2, "iterations": 20, "fixed_identity": False},
    }


def test_formal_execution_plan_has_independent_visit_positions():
    plan = execution_plan(UserDict(_config()))
    assert plan == tuple(range(4)) + tuple(range(4, 28)) + tuple(range(4, 28)) + tuple(
        range(28, 32)
    )
    assert len(plan) == 56
    assert [i for i, physical in enumerate(plan) if physical == 7] == [7, 31]
    assert sum(_config()["text_config"]["layer_types"][i] == "full_attention" for i in plan) == 14


@pytest.mark.parametrize(
    "path,value",
    [
        (("loop_settings", "start"), True),
        (("loop_settings", "end"), 33),
        (("loop_settings", "eval_count"), 0),
        (("loop_settings", "counts"), [1, 2]),
        (("text_config", "layer_types"), ["linear_attention"] * 32),
        (("text_config", "layer_types"), ["bad"] * 32),
        (("text_config", "layer_types"), ["full_attention"]),
        (("mhc", "start"), 3),
        (("mhc", "end"), 29),
        (("mhc", "streams"), 3),
        (("mhc", "iterations"), 0),
        (("mhc", "fixed_identity"), 1),
        (("mhc", "pre_scale"), float("nan")),
        (("mhc", "pre_scale"), 0),
        (("mhc", "extra"), 1),
    ],
)
def test_invalid_checkpoint_configuration_is_rejected(path, value):
    config = _config()
    config[path[0]][path[1]] = value
    with pytest.raises(ValueError):
        execution_plan(config)


def test_mhc_may_fit_any_one_phase_and_may_be_absent():
    config = _config()
    for first, last in ((0, 4), (4, 28), (28, 32)):
        config["mhc"].update(start=first, end=last)
        assert len(execution_plan(config)) == 56
    config["mhc"] = None
    assert len(execution_plan(config)) == 56
    config["loop_settings"] = None
    with pytest.raises(ValueError):
        execution_plan(config)


def _settings(**updates):
    settings = {"start": 4, "end": 6, "streams": 2, "iterations": 1, "fixed_identity": False}
    settings.update(updates)
    return settings


def test_mhc_known_asymmetric_routing_and_merge():
    router = MHCRouter(2, _settings())
    with torch.no_grad():
        router.weight.zero_()
        router.bias.copy_(
            torch.tensor(
                [
                    math.log(3),
                    -math.log(3),
                    math.log(3),
                    0,
                    0,
                    math.log(2),
                    math.log(3),
                    math.log(4),
                ]
            )
        )
    residual = torch.tensor([[[2.0, -4.0], [6.0, 8.0]]])
    branch, post, mix = router(residual)
    torch.testing.assert_close(branch, torch.tensor([[3.0, -1.0]]))
    torch.testing.assert_close(post, torch.tensor([[1.5, 1.0]]))
    expected_mix = torch.tensor([[[7 / 16, 7 / 13], [9 / 16, 6 / 13]]])
    torch.testing.assert_close(mix, expected_mix)
    expected = expected_mix @ residual + torch.tensor([[[4.5, -1.5], [3.0, -1.0]]])
    torch.testing.assert_close(MHCRouter.merge(residual, branch, post, mix), expected)


def test_mhc_initial_bias_and_identity_routing():
    router = MHCRouter(1, _settings(fixed_identity=True, pre_scale=2.0))
    branch, post, mix = router(torch.tensor([[[4.0], [8.0]]]))
    torch.testing.assert_close(branch, torch.tensor([[14.0]]))
    torch.testing.assert_close(post, torch.ones(1, 2))
    torch.testing.assert_close(mix, torch.eye(2).unsqueeze(0))
    torch.testing.assert_close(
        MHCRouter.merge(torch.tensor([[[4.0], [8.0]]]), branch, post, mix),
        torch.tensor([[[18.0], [22.0]]]),
    )


def _reference_router(residual, weight, bias, streams, iterations, scale):
    # Independent probability-space Sinkhorn and explicit FP32 projection.
    flat = residual.float().flatten(-2)
    flat = flat / torch.sqrt((flat * flat).mean(-1, keepdim=True) + 1e-6)
    logits = flat @ weight.T + bias
    pre = logits[..., :streams].sigmoid()
    post = 2 * logits[..., streams : 2 * streams].sigmoid()
    mix = logits[..., 2 * streams :].reshape(*logits.shape[:-1], streams, streams).exp()
    for _ in range(iterations):
        mix = mix / mix.sum(-1, keepdim=True)
        mix = mix / mix.sum(-2, keepdim=True)
    branch = (pre.to(residual.dtype).unsqueeze(-2) @ residual).squeeze(-2) * scale
    return branch, post, mix


@pytest.mark.parametrize("streams", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mhc_matches_independent_probability_space_reference(streams, dtype):
    generator = torch.Generator().manual_seed(420 + streams)
    settings = _settings(streams=streams, iterations=3, pre_scale=1.25)
    router = MHCRouter(3, settings)
    with torch.no_grad():
        router.weight.copy_(torch.randn(router.weight.shape, generator=generator) * 0.23)
        router.bias.copy_(torch.randn(router.bias.shape, generator=generator) * 0.37)
    residual = torch.randn((2, 3, streams, 3), generator=generator).to(dtype)
    branch, post, mix = router(residual)
    expected_branch, expected_post, expected_mix = _reference_router(
        residual, router.weight, router.bias, streams, 3, 1.25
    )
    tolerance = {"rtol": 0, "atol": 0} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(branch, expected_branch, **tolerance)
    torch.testing.assert_close(post, expected_post, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mix, expected_mix, rtol=1e-5, atol=1e-6)
    expected_merged = (expected_mix.to(dtype) @ residual) + (
        expected_post.to(dtype).unsqueeze(-1) * expected_branch.unsqueeze(-2)
    )
    torch.testing.assert_close(
        MHCRouter.merge(residual, branch, post, mix), expected_merged, **tolerance
    )


def test_bfloat16_merge_rounds_each_checkpoint_operation():
    residual = torch.tensor([[[1.0390625], [-2.140625]]], dtype=torch.bfloat16)
    branch = torch.tensor([[0.734375]], dtype=torch.bfloat16)
    post = torch.tensor([[1.173, 0.619]], dtype=torch.float32)
    mix = torch.tensor([[[0.317, 0.683], [0.727, 0.273]]], dtype=torch.float32)
    # BF16 coefficient conversion, BF16 matmul result, BF16 product, then BF16 sum.
    result = MHCRouter.merge(residual, branch, post, mix)
    expected = torch.empty_like(residual)
    for stream in range(2):
        coefficients = mix[0, stream].to(torch.bfloat16).float().tolist()
        inputs = residual[0, :, 0].float().tolist()
        mixed = torch.tensor(sum(a * b for a, b in zip(coefficients, inputs)), dtype=torch.bfloat16)
        update = torch.tensor(
            float(post[0, stream].to(torch.bfloat16)) * float(branch[0, 0]), dtype=torch.bfloat16
        )
        expected[0, stream, 0] = torch.tensor(float(mixed) + float(update), dtype=torch.bfloat16)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_router_keeps_original_fp32_values_through_parent_dtype_cast():
    router = MHCRouter(2, _settings())
    with torch.no_grad():
        router.weight.fill_(1.00123)
        router.bias.fill_(-0.1234567)
    original = copy.deepcopy(router.state_dict())
    assert not torch.equal(original["weight"], original["weight"].bfloat16().float())
    model = nn.Sequential(router, nn.Linear(2, 2))
    model.to(dtype=torch.bfloat16)
    assert model[1].weight.dtype == torch.bfloat16
    for name, value in router.state_dict().items():
        assert value.dtype == torch.float32
        assert torch.equal(value, original[name])


def test_mhc_enter_leave_each_loop_visit():
    settings = _settings()
    hidden = torch.tensor([[2.0, -1.0], [4.0, 6.0]])
    for _ in range(2):
        streams = enter(hidden, 4, settings)
        assert streams.is_contiguous()
        torch.testing.assert_close(streams[:, 0], hidden)
        torch.testing.assert_close(streams[:, 1], hidden)
        streams = streams + torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        carried = leave(streams, 4, settings)
        assert carried.shape == (2, 4)
        torch.testing.assert_close(enter(carried, 5, settings), streams)
        hidden = leave(streams, 5, settings)
    torch.testing.assert_close(hidden, torch.tensor([[6.0, 5.0], [8.0, 12.0]]))
