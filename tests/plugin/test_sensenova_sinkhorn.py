"""Compare with the model's FP32 logsumexp sequence.

The 2e-5 relative and 2e-6 absolute tolerances allow FP32 reduction-order and
CUDA transcendental rounding differences across 40 alternating iterations;
they are operator-level bounds, not a measured end-to-end accuracy guarantee.
"""

import pytest
import torch

from vllm_rlt.models.sensenova_loop.sinkhorn import log_sinkhorn

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _reference(scores, iterations):
    for _ in range(iterations):
        scores = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
        scores = scores - torch.logsumexp(scores, dim=-2, keepdim=True)
    return scores.exp()


@pytest.mark.parametrize("streams", [2, 4])
@pytest.mark.parametrize("iterations", [0, 1, 20, 40])
@pytest.mark.parametrize("layout", ["contiguous", "sliced", "transposed", "broadcast", "unbatched"])
def test_matches_log_space_reference(streams, iterations, layout):
    generator = torch.Generator(device="cuda").manual_seed(101 + streams)
    if layout == "sliced":
        scores = torch.randn((2, 3, streams, streams * 2), device="cuda", generator=generator)[
            ..., ::2
        ]
    elif layout == "transposed":
        scores = (
            torch.randn((3, 2, streams, streams), device="cuda", generator=generator)
            .transpose(0, 1)
            .transpose(-1, -2)
        )
    elif layout == "broadcast":
        scores = torch.randn((1, 3, streams, streams), device="cuda", generator=generator).expand(
            2, -1, -1, -1
        )
    elif layout == "unbatched":
        scores = torch.randn((streams, streams), device="cuda", generator=generator)
    else:
        scores = torch.randn((2, 3, streams, streams), device="cuda", generator=generator)
    actual = log_sinkhorn(scores, iterations)
    assert actual.shape == scores.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, _reference(scores, iterations), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("streams", [2, 4])
@pytest.mark.parametrize("iterations", [1, 20])
@pytest.mark.parametrize("magnitude", [100.0, 10000.0, 1e30])
def test_extreme_finite_scores(streams, iterations, magnitude):
    scores = torch.full((2, streams, streams), -magnitude, device="cuda")
    scores[0].diagonal().fill_(magnitude)
    scores[1, :, 0] = magnitude
    actual = log_sinkhorn(scores, iterations)
    torch.testing.assert_close(
        actual, _reference(scores, iterations), rtol=2e-5, atol=2e-6, equal_nan=True
    )


@pytest.mark.parametrize("streams", [2, 4])
def test_empty_batch(streams):
    scores = torch.empty((2, 0, streams, streams), device="cuda")
    assert log_sinkhorn(scores, 20).shape == scores.shape


def test_rejects_unsupported_inputs():
    scores = torch.zeros((2, 2), device="cuda")
    with pytest.raises(ValueError):
        log_sinkhorn(scores.cpu(), 1)
    with pytest.raises(ValueError):
        log_sinkhorn(scores.half(), 1)
    with pytest.raises(ValueError):
        log_sinkhorn(torch.zeros((3, 3), device="cuda"), 1)
    with pytest.raises(ValueError):
        log_sinkhorn(scores, -1)
    with pytest.raises(ValueError):
        log_sinkhorn(scores, True)
    with pytest.raises(ValueError):
        log_sinkhorn(scores.requires_grad_(), 1)
