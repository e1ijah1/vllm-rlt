import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def transformers_qwen():
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5 import modeling_qwen3_5

    return modeling_qwen3_5


def _reference(q, k, v, decay, beta, state=None):
    batch, length, heads, width = q.shape
    value_width = v.shape[-1]
    if state is None:
        state = torch.zeros(batch, heads, width, value_width, dtype=torch.float32)
    else:
        state = state.clone().float()
    result = []
    for token in range(length):
        current_q = q[:, token].float()
        current_k = k[:, token].float()
        current_q = current_q * torch.rsqrt(current_q.square().sum(-1, keepdim=True) + 1e-6)
        current_k = current_k * torch.rsqrt(current_k.square().sum(-1, keepdim=True) + 1e-6)
        current_q = current_q * width**-0.5
        current_v = v[:, token].float()
        state = state * decay[:, token].float().exp()[..., None, None]
        remembered = torch.einsum("bhkv,bhk->bhv", state, current_k)
        delta = (current_v - remembered) * beta[:, token].float().unsqueeze(-1)
        state = state + current_k.unsqueeze(-1) * delta.unsqueeze(-2)
        result.append(torch.einsum("bhkv,bhk->bhv", state, current_q))
    return torch.stack(result, dim=1).to(q.dtype), state


@pytest.mark.parametrize("length", [1, 3, 5])
def test_tiny_gdn_reference_matches_hf_recurrence_and_chunk(transformers_qwen, length):
    generator = torch.Generator().manual_seed(71 + length)
    q = torch.randn(1, length, 2, 4, generator=generator)
    k = torch.randn(1, length, 2, 4, generator=generator)
    v = torch.randn(1, length, 2, 3, generator=generator)
    decay = -torch.rand(1, length, 2, generator=generator)
    beta = torch.rand(1, length, 2, generator=generator)
    initial = torch.randn(1, 2, 4, 3, generator=generator) * 0.1
    expected, expected_state = _reference(q, k, v, decay, beta, initial)
    fn = transformers_qwen.torch_recurrent_gated_delta_rule.__wrapped__
    actual, actual_state = fn(
        q,
        k,
        v,
        g=decay,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-5)
    assert torch.isfinite(actual).all() and torch.isfinite(actual_state).all()
    if length > 1:
        left, left_state = fn(
            q[:, :1],
            k[:, :1],
            v[:, :1],
            g=decay[:, :1],
            beta=beta[:, :1],
            initial_state=initial,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        right, right_state = fn(
            q[:, 1:],
            k[:, 1:],
            v[:, 1:],
            g=decay[:, 1:],
            beta=beta[:, 1:],
            initial_state=left_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(torch.cat((left, right), dim=1), expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(right_state, expected_state, rtol=1e-4, atol=1e-5)


def test_tiny_gdn_chunk_kernel_matches_independent_recurrence(transformers_qwen):
    generator = torch.Generator().manual_seed(104)
    q = torch.randn(1, 5, 2, 4, generator=generator)
    k = torch.randn(1, 5, 2, 4, generator=generator)
    v = torch.randn(1, 5, 2, 4, generator=generator)
    decay = -torch.rand(1, 5, 2, generator=generator)
    beta = torch.rand(1, 5, 2, generator=generator)
    expected, expected_state = _reference(q, k, v, decay, beta)
    fn = transformers_qwen.torch_chunk_gated_delta_rule.__wrapped__
    actual, state = fn(
        q,
        k,
        v,
        g=decay,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(state, expected_state, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunks", [(69,), (1, 3, 65)])
def test_vllm_fused_recurrent_gdn_matches_reference(dtype, chunks):
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule,
    )

    generator = torch.Generator().manual_seed(249)
    length, heads, width = 69, 2, 128
    q = torch.randn(1, length, heads, width, generator=generator).to(dtype)
    k = torch.randn(1, length, heads, width, generator=generator).to(dtype)
    v = torch.randn(1, length, heads, width, generator=generator).to(dtype)
    decay = -torch.rand(1, length, heads, generator=generator)
    beta = torch.rand(1, length, heads, generator=generator)
    initial = torch.randn(1, heads, width, width, generator=generator) * 0.1
    expected, expected_state = _reference(q, k, v, decay, beta, initial)

    q, k, v, decay, beta = (x.cuda() for x in (q, k, v, decay, beta))
    state = torch.zeros(2, heads, width, width, device="cuda", dtype=torch.float32)
    state[1] = initial.transpose(-1, -2).cuda()
    outputs = []
    start = 0
    for size in chunks:
        end = start + size
        indices = torch.ones((1, size), device="cuda", dtype=torch.int32)
        output, state = fused_recurrent_gated_delta_rule(
            q[:, start:end].contiguous(),
            k[:, start:end].contiguous(),
            v[:, start:end].contiguous(),
            g=decay[:, start:end].contiguous(),
            beta=beta[:, start:end].contiguous(),
            initial_state=state,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(output)
        start = end

    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (2e-2, 2e-3)
    torch.testing.assert_close(torch.cat(outputs, dim=1).cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        state[1:2].transpose(-1, -2).cpu(), expected_state, rtol=rtol, atol=atol
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vllm_packed_decode_gdn_matches_reference(dtype):
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    generator = torch.Generator().manual_seed(251)
    heads, width, length = 2, 128, 5
    q, k, v = (
        torch.randn(1, length, heads, width, generator=generator).to(dtype) for _ in range(3)
    )
    a = torch.randn(1, length, heads, generator=generator).to(dtype)
    b = torch.randn(1, length, heads, generator=generator).to(dtype)
    a_log = torch.randn(heads, generator=generator)
    dt_bias = torch.randn(heads, generator=generator)
    decay = -a_log.exp() * F.softplus(a.float() + dt_bias)
    beta = b.float().sigmoid()
    initial = torch.randn(1, heads, width, width, generator=generator) * 0.1
    expected, expected_state = _reference(q, k, v, decay, beta, initial)
    state = torch.zeros(2, heads, width, width, device="cuda", dtype=torch.float32)
    state[1] = initial.transpose(-1, -2).cuda()
    outputs = []
    for token in range(length):
        mixed = torch.cat(
            (q[:, token].flatten(1), k[:, token].flatten(1), v[:, token].flatten(1)), dim=-1
        ).cuda()
        output = torch.empty(1, 1, heads, width, dtype=dtype, device="cuda")
        output, state = fused_recurrent_gated_delta_rule_packed_decode(
            mixed,
            a[:, token].cuda(),
            b[:, token].cuda(),
            a_log.cuda(),
            dt_bias.cuda(),
            width**-0.5,
            state,
            output,
            torch.ones(1, dtype=torch.int32, device="cuda"),
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(output)
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (2e-2, 2e-3)
    torch.testing.assert_close(torch.cat(outputs, dim=1).cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        state[1:2].transpose(-1, -2).cpu(), expected_state, rtol=rtol, atol=atol
    )


@pytest.mark.gpu
@pytest.mark.parametrize("chunks", [(65,), (1, 64), (17, 48)])
def test_vllm_flashinfer_prefill_gdn_matches_reference(chunks):
    pytest.importorskip("flashinfer")
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fi_chunk_gated_delta_rule,
    )

    generator = torch.Generator().manual_seed(253)
    length, heads, width = 65, 32, 128
    q, k, v = (
        torch.randn(1, length, heads, width, generator=generator).bfloat16() for _ in range(3)
    )
    decay = -torch.rand(1, length, heads, generator=generator)
    beta = torch.rand(1, length, heads, generator=generator)
    initial = torch.randn(1, heads, width, width, generator=generator) * 0.1
    expected, expected_state = _reference(q, k, v, decay, beta, initial)
    q, k, v, decay, beta = (tensor.cuda() for tensor in (q, k, v, decay, beta))
    state = initial.transpose(-1, -2).contiguous().cuda()
    outputs = []
    start = 0
    for size in chunks:
        end = start + size
        output, state = fi_chunk_gated_delta_rule(
            q[:, start:end].contiguous(),
            k[:, start:end].contiguous(),
            v[:, start:end].contiguous(),
            decay[:, start:end].exp().contiguous(),
            beta[:, start:end].contiguous(),
            initial_state=state,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, size], dtype=torch.int32, device="cuda"),
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(output)
        start = end
    torch.testing.assert_close(torch.cat(outputs, dim=1).cpu(), expected, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(state.transpose(-1, -2).cpu(), expected_state, rtol=2e-2, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("chunks", [(9,), (1, 3, 5)])
def test_vllm_causal_conv_gdn_matches_reference(chunks):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    generator = torch.Generator().manual_seed(257)
    length, channels, width = 9, 64, 4
    x = torch.randn(length, channels, generator=generator).bfloat16()
    weight = torch.randn(channels, width, generator=generator).bfloat16()
    initial = torch.randn(channels, width - 1, generator=generator).bfloat16()
    expected_state = initial.clone()
    expected = []
    for token in range(length):
        history = torch.cat((expected_state, x[token, :, None]), dim=-1)
        expected.append(F.silu((history.float() * weight.float()).sum(-1)).bfloat16())
        expected_state = history[:, 1:]
    expected = torch.stack(expected)
    state = torch.zeros(2, channels, width - 1, dtype=torch.bfloat16, device="cuda")
    state[1] = initial.cuda()
    inputs = x.cuda()
    weight = weight.cuda()
    outputs = []
    start = 0
    for size in chunks:
        end = start + size
        output = causal_conv1d_fn(
            inputs[start:end].transpose(0, 1),
            weight,
            None,
            state,
            query_start_loc=torch.tensor([0, size], dtype=torch.int32, device="cuda"),
            cache_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
            has_initial_state=torch.tensor([True], device="cuda"),
            activation="silu",
        )
        outputs.append(output.transpose(0, 1))
        start = end
    torch.testing.assert_close(torch.cat(outputs).cpu(), expected, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(state[1].cpu(), expected_state, rtol=0, atol=0)
