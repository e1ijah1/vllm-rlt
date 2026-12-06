"""Optional CUDA FP32 log-space Sinkhorn for SenseNova routing scores.

The fused reduction follows vLLM's Apache-2.0 SenseNova mHC Sinkhorn kernel
in vllm/model_executor/kernels/mhc/sensenova_loop.py, with general input
strides and batch dimensions. Copyright contributors to the vLLM project.
"""

import math

import torch
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _sinkhorn_kernel(
    scores,
    output,
    BATCH_SHAPE: tl.constexpr,
    BATCH_STRIDES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    STREAMS: tl.constexpr,
    ITERATIONS: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    index = batch
    offset = tl.full((), 0, tl.int64)
    for dim in tl.static_range(len(BATCH_SHAPE) - 1, -1, -1):
        offset += (index % BATCH_SHAPE[dim]) * BATCH_STRIDES[dim]
        index = index // BATCH_SHAPE[dim]
    row = tl.arange(0, STREAMS)
    col = tl.arange(0, STREAMS)
    values = tl.load(scores + offset + row[:, None] * ROW_STRIDE + col[None, :] * COL_STRIDE)
    for _ in range(ITERATIONS):
        maximum = tl.max(values, axis=1)
        normalizer = maximum + tldevice.log(tl.sum(tldevice.exp(values - maximum[:, None]), axis=1))
        values = values - normalizer[:, None]
        maximum = tl.max(values, axis=0)
        normalizer = maximum + tldevice.log(tl.sum(tldevice.exp(values - maximum[None, :]), axis=0))
        values = values - normalizer[None, :]
    tl.store(
        output + batch * STREAMS * STREAMS + row[:, None] * STREAMS + col[None, :],
        tldevice.exp(values),
    )


def log_sinkhorn(scores: torch.Tensor, iterations: int) -> torch.Tensor:
    """Return exp of alternating row/column logsumexp-normalized scores.

    Scores must be a CUDA float32 tensor shaped ``(..., streams, streams)``,
    with streams 2 or 4 and finite values. Arbitrary strided and broadcast
    inputs and empty batch dimensions are supported; the output is contiguous
    with the same shape, dtype and device. Zero iterations returns exp(scores).
    Non-finite inputs and autograd are outside this inference-only contract.
    The caller owns dispatch and the CPU/other-dtype fallback. Like PyTorch,
    extreme finite values can overflow intermediate FP32 subtraction or exp.
    """
    if scores.device.type != "cuda" or scores.dtype != torch.float32:
        raise ValueError("scores must be a CUDA float32 tensor")
    if scores.ndim < 2 or scores.shape[-1] not in (2, 4) or scores.shape[-2] != scores.shape[-1]:
        raise ValueError("scores must have shape (..., streams, streams), with streams 2 or 4")
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if scores.requires_grad:
        raise ValueError("log_sinkhorn is inference-only")
    output = torch.empty(scores.shape, dtype=scores.dtype, device=scores.device)
    batches = math.prod(scores.shape[:-2])
    if batches:
        _sinkhorn_kernel[(batches,)](
            scores,
            output,
            tuple(scores.shape[:-2]),
            tuple(scores.stride()[:-2]),
            scores.stride(-2),
            scores.stride(-1),
            scores.shape[-1],
            iterations,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return output
