"""SenseNova Loop execution order and mHC operations.

Adapted from OpenSenseNova's Apache-2.0 SenseNova-Loop-9B checkpoint
modeling_sensenova_loop.py (SHA256:
26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b).
The repository's Apache-2.0 LICENSE applies to this adaptation.
"""

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from vllm_rlt.models.sensenova_loop.sinkhorn import log_sinkhorn


def execution_plan(config: Mapping) -> tuple[int, ...]:
    """Validate the checkpoint's fixed loop and return physical visit order."""
    loop = config.get("loop_settings")
    if not isinstance(loop, Mapping):
        raise ValueError("This implementation requires explicit loop_settings")

    text = config["text_config"]
    layers = text["num_hidden_layers"]
    start, end, count = (loop.get(key) for key in ("start", "end", "eval_count"))
    if any(type(value) is not int for value in (layers, start, end, count)) or not (
        0 <= start < end <= layers and count >= 1
    ):
        raise ValueError("Invalid Loop interval or eval_count")
    if loop.get("counts") != [count]:
        raise ValueError("Only fixed-count Loop checkpoints are supported")

    layer_types = text["layer_types"]
    if len(layer_types) != layers or set(layer_types) - {"full_attention", "linear_attention"}:
        raise ValueError("Unexpected physical layer types")
    if "full_attention" not in layer_types:
        raise ValueError(
            "At least one full-attention layer is required for sequence-length tracking"
        )

    mhc = config.get("mhc")
    if mhc is not None:
        if not isinstance(mhc, Mapping):
            raise ValueError("Invalid MHC configuration")
        first, last, streams, iterations = (
            mhc.get(key) for key in ("start", "end", "streams", "iterations")
        )
        if (
            any(type(value) is not int for value in (first, last, streams, iterations))
            or not 0 <= first < last <= layers
            or streams not in (2, 4)
            or iterations < 1
        ):
            raise ValueError("Invalid MHC range, stream count, or iterations")
        if type(mhc.get("fixed_identity")) is not bool:
            raise ValueError("MHC fixed_identity must be a boolean")
        scale = mhc.get("pre_scale", 1.0)
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid MHC pre_scale")
        if set(mhc) - {"start", "end", "streams", "iterations", "fixed_identity", "pre_scale"}:
            raise ValueError("Unknown MHC configuration fields")
        boundaries = (0, start, end, layers)
        if not any(a <= first < last <= b for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("MHC cannot cross a Loop phase boundary")

    return tuple(range(start)) + tuple(range(start, end)) * count + tuple(range(end, layers))


class MHCRouter(nn.Module):
    """Route residual streams with FP32 logits and checkpoint dtype boundaries."""

    def __init__(self, dim, settings):
        super().__init__()
        self.streams = settings["streams"]
        self.iterations = settings["iterations"]
        self.fixed_identity = settings["fixed_identity"]
        self.pre_scale = settings.get("pre_scale", 1.0)
        streams = self.streams
        outputs = 2 * streams + (0 if self.fixed_identity else streams * streams)
        self.weight = nn.Parameter(torch.zeros(outputs, streams * dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(outputs, dtype=torch.float32))
        probabilities = {2: (0.25, 0.75), 4: (0.0625, 0.1875, 0.25, 0.5)}[streams]
        with torch.no_grad():
            self.bias[:streams].copy_(torch.logit(torch.tensor(probabilities)))
            if not self.fixed_identity:
                diagonal = math.log((1 - (streams - 1) / 16) * 16)
                self.bias[2 * streams :].copy_((torch.eye(streams) * diagonal).flatten())

    def _apply(self, fn, recurse=True):
        # Do not round the original FP32 values through the target model dtype.
        def preserve(tensor):
            result = fn(tensor)
            if tensor.is_floating_point() and result.dtype != torch.float32:
                if tensor.device.type == "meta" and result.device.type != "meta":
                    return torch.empty_like(result, dtype=torch.float32)
                return tensor.to(device=result.device, dtype=torch.float32)
            return result

        return super()._apply(preserve, recurse=recurse)

    def forward(self, residual):
        if self.weight.dtype != torch.float32 or self.bias.dtype != torch.float32:
            raise RuntimeError(
                "mHC routers require FP32 parameters; configure FSDP per-module precision"
            )
        with torch.autocast(device_type=residual.device.type, enabled=False):
            flat = residual.flatten(-2).float()
            normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
            logits = F.linear(normalized, self.weight, self.bias)
            streams = self.streams
            pre = logits[..., :streams].sigmoid()
            post = 2 * logits[..., streams : 2 * streams].sigmoid()
            if self.fixed_identity:
                mix = torch.eye(streams, device=flat.device, dtype=torch.float32).expand(
                    *flat.shape[:-1], streams, streams
                )
            else:
                scores = logits[..., 2 * streams :].unflatten(-1, (streams, streams))
                if scores.is_cuda:
                    mix = log_sinkhorn(scores, self.iterations)
                else:
                    for _ in range(self.iterations):
                        scores = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
                        scores = scores - torch.logsumexp(scores, dim=-2, keepdim=True)
                    mix = scores.exp()
            branch = torch.matmul(pre.to(residual.dtype).unsqueeze(-2), residual).squeeze(-2)
            if self.pre_scale != 1.0:
                branch = branch * self.pre_scale
        return branch, post, mix

    @staticmethod
    def merge(residual, branch, post, mix):
        with torch.autocast(device_type=residual.device.type, enabled=False):
            mixed = torch.matmul(mix.to(residual.dtype), residual)
            update = post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
            return mixed + update


def enter(hidden, physical, settings):
    """Expand streams at the first mHC layer, otherwise restore their shape."""
    if physical == settings["start"]:
        return (
            hidden.unsqueeze(-2)
            .expand(*hidden.shape[:-1], settings["streams"], hidden.shape[-1])
            .contiguous()
        )
    return hidden.unflatten(-1, (settings["streams"], -1))


def leave(residual, physical, settings):
    """Average at the last mHC layer, otherwise carry flattened streams."""
    return residual.mean(-2) if physical == settings["end"] - 1 else residual.flatten(-2)
