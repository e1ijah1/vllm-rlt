from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

pytest.importorskip("vllm")

from vllm_rlt.models.sensenova_loop.gated_norm import SenseNovaGatedRMSNorm


def _reference(x, gate, weight, eps):
    value = x.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    weighted = (normalized.to(x.dtype) * weight).to(x.dtype)
    return (weighted.float() * F.silu(gate.float())).to(x.dtype)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_gated_norm_preserves_checkpoint_bfloat16_rounding(device):
    generator = torch.Generator(device=device).manual_seed(7)
    x = torch.randn((5, 32, 128), generator=generator, device=device, dtype=torch.bfloat16)
    # z is a non-contiguous split of a packed projection as in Qwen3.5.
    packed = torch.randn((5, 32, 256), generator=generator, device=device, dtype=torch.bfloat16)
    gate = packed[..., :128]
    weight = nn.Parameter(
        (torch.randn((128,), generator=generator, device=device) * 0.1 + 1).to(torch.bfloat16)
    )
    norm = SenseNovaGatedRMSNorm(
        SimpleNamespace(weight=weight, eps=1e-6, norm_before_gate=True, activation="silu")
    )
    expected = _reference(x, gate, weight, norm.eps)
    actual = norm(x, gate)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
    assert actual.shape == x.shape and actual.dtype == x.dtype

    full_precision = x.float()
    full_precision *= torch.rsqrt(full_precision.square().mean(-1, keepdim=True) + norm.eps)
    fused_reference = (full_precision * weight.float() * F.silu(gate.float())).to(x.dtype)
    assert not torch.equal(expected, fused_reference)
