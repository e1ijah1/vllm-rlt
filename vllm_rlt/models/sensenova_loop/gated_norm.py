"""SenseNova's Qwen3.5 gated RMSNorm rounding semantics."""

import torch
from torch import nn
from torch.nn import functional as F
from vllm.triton_utils import tl, triton


@triton.jit
def _gated_norm_kernel(
    X,
    Z,
    W,
    Y,
    stride_x_token: tl.constexpr,
    stride_x_head: tl.constexpr,
    stride_z_token: tl.constexpr,
    stride_z_head: tl.constexpr,
    HEADS: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    head = row % HEADS
    col = tl.arange(0, BLOCK)
    mask = col < N
    x = tl.load(X + token * stride_x_token + head * stride_x_head + col, mask=mask, other=0).to(tl.float32)
    z = tl.load(Z + token * stride_z_token + head * stride_z_head + col, mask=mask, other=0).to(tl.float32)
    w = tl.load(W + col, mask=mask, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    # The checkpoint rounds both normalized x and its multiplication by the
    # BF16 weight before applying FP32 SiLU, rather than one final cast.
    normalized = (x * inv).to(tl.bfloat16).to(tl.float32)
    weighted = (normalized * w).to(tl.bfloat16).to(tl.float32)
    result = weighted * (z * tl.sigmoid(z))
    tl.store(Y + row * N + col, result, mask=mask)


class SenseNovaGatedRMSNorm(nn.Module):
    """Apply the checkpoint's BF16 intermediate rounding to GDN outputs."""

    def __init__(self, source: nn.Module):
        super().__init__()
        self.weight = source.weight
        self.eps = source.eps
        self.norm_before_gate = source.norm_before_gate
        self.activation = source.activation

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cuda":
            value = x.float()
            normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
            return ((self.weight * normalized.to(x.dtype)) * F.silu(gate.float())).to(x.dtype)
        n = x.shape[-1]
        tokens, heads = x.shape[:2]
        output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        _gated_norm_kernel[(tokens * heads,)](
            x,
            gate,
            self.weight,
            output,
            x.stride(0),
            x.stride(1),
            gate.stride(0),
            gate.stride(1),
            heads,
            n,
            self.eps,
            triton.next_power_of_2(n),
        )
        return output
