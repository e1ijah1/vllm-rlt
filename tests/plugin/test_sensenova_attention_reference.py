import json
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 5, 65])
def test_fused_qk_norm_partial_rope_gate_matches_reference(tokens):
    from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate

    generator = torch.Generator().manual_seed(263 + tokens)
    q_heads, kv_heads, width, rotary = 16, 4, 256, 64
    q_gate = torch.randn(tokens, q_heads, 2, width, generator=generator).bfloat16().cuda()
    key = torch.randn(tokens, kv_heads, width, generator=generator).bfloat16().cuda()
    q_weight = (torch.randn(width, generator=generator) * 0.1).bfloat16().cuda()
    k_weight = (torch.randn(width, generator=generator) * 0.1).bfloat16().cuda()
    positions = torch.arange(tokens, device="cuda", dtype=torch.long)
    frequencies = torch.arange(0, rotary, 2, device="cuda", dtype=torch.float32)
    frequencies = 1.0 / (10000.0 ** (frequencies / rotary))
    angles = positions.float()[:, None] * frequencies[None, :]
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    cache = torch.cat((cos, sin), dim=-1).contiguous()

    def reference(value, weight):
        value = value.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        value = (value * (1 + weight.float())).bfloat16()
        first, second = value[..., : rotary // 2], value[..., rotary // 2 : rotary]
        cos_value, sin_value = cos[:, None, :], sin[:, None, :]
        return torch.cat(
            (
                first * cos_value - second * sin_value,
                second * cos_value + first * sin_value,
                value[..., rotary:],
            ),
            dim=-1,
        )

    expected_q = reference(q_gate[:, :, 0], q_weight)
    expected_k = reference(key, k_weight)
    q, k, gate = fused_qk_rmsnorm_rope_gate(
        q_gate.flatten(1),
        key.flatten(1),
        q_weight,
        k_weight,
        cache,
        positions,
        1e-6,
        q_heads,
        kv_heads,
        width,
        rotary,
        norm_beta=1.0,
    )
    assert torch.equal(gate.view_as(q_gate[:, :, 1]), q_gate[:, :, 1])
    torch.testing.assert_close(q.view_as(expected_q), expected_q, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(k.view_as(expected_k), expected_k, rtol=2e-2, atol=2e-3)


def test_checkpoint_yarn_frequencies_match_official_reference():
    pytest.importorskip("vllm")
    pytest.importorskip("transformers")
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    path = os.environ.get("SENSENOVA_MODEL")
    if path is None:
        pytest.skip("set SENSENOVA_MODEL to use checkpoint rotary settings")
    config = json.loads((Path(path) / "config.json").read_text())["text_config"]
    rope = config["rope_parameters"]
    text = Qwen3_5TextConfig(**config)
    official = Qwen3_5TextRotaryEmbedding(text)
    rlt = MRotaryEmbedding.__new__(MRotaryEmbedding)
    rlt.rotary_dim = int(config["head_dim"] * rope["partial_rotary_factor"])
    rlt.base = rope["rope_theta"]
    rlt.max_position_embeddings = rope["original_max_position_embeddings"]
    rlt.scaling_factor = rope["factor"]
    rlt.beta_fast, rlt.beta_slow, rlt.truncate = 32, 1, True
    actual = rlt._compute_inv_freq(rlt.scaling_factor)
    torch.testing.assert_close(actual, official.inv_freq, rtol=1e-6, atol=1e-8)
