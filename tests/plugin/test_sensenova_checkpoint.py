import hashlib
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def model_dir():
    configured = os.environ.get("SENSENOVA_MODEL")
    if configured is None:
        pytest.skip("SENSENOVA_MODEL is not configured; real checkpoint not checked")
    assert configured.strip(), "SENSENOVA_MODEL must name an existing checkpoint directory"
    path = Path(configured).expanduser()
    assert path.is_dir(), f"SENSENOVA_MODEL is not a directory: {path}"
    return path


def read_json(model_dir, name):
    path = model_dir / name
    assert path.is_file(), f"Checkpoint file is missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name,expected",
    [
        ("config.json", "614dbd44b3a7fba8cd3adf5118b91ee40d51765b874de9dfadf67ea4e16ba68e"),
        (
            "modeling_sensenova_loop.py",
            "26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b",
        ),
        (
            "model.safetensors.index.json",
            "5b08dd67871b9fb374204c851e6279c71f3e249d486c36661a158fea28080707",
        ),
    ],
)
def test_formal_checkpoint_selected_file_hashes(model_dir, name, expected):
    path = model_dir / name
    assert path.is_file(), f"Checkpoint file is missing: {path}"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (
        f"Snapshot mismatch for {path}: expected SHA-256 {expected}, got {actual}"
    )


def test_formal_checkpoint_configuration_and_execution_visits(model_dir):
    config = read_json(model_dir, "config.json")
    assert config["model_type"] == "sensenova_loop"
    assert config["architectures"] == ["SenseNovaLoopForConditionalGeneration"]
    assert config["text_config"]["model_type"] == "qwen3_5_text"
    assert config["loop_settings"] == {"start": 4, "end": 28, "eval_count": 2, "counts": [2]}
    assert config["text_config"]["num_hidden_layers"] == 32
    assert (
        config["text_config"]["layer_types"]
        == ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8
    )
    pytest.importorskip("torch", reason="execution_plan requires PyTorch")
    from vllm_rlt.models.sensenova_loop.ops import execution_plan

    plan = execution_plan(config)
    assert plan == tuple(range(4)) + tuple(range(4, 28)) * 2 + tuple(range(28, 32))
    assert len(plan) == 56
    assert [visit for visit, physical in enumerate(plan) if physical == 4] == [4, 28]
    assert [visit for visit, physical in enumerate(plan) if physical == 27] == [27, 51]
    assert (
        sum(config["text_config"]["layer_types"][physical] == "full_attention" for physical in plan)
        == 14
    )


def test_formal_checkpoint_index_shards_and_tensor_headers(model_dir):
    safetensors = pytest.importorskip(
        "safetensors", reason="safetensors is required to inspect checkpoint headers"
    )
    index = read_json(model_dir, "model.safetensors.index.json")
    weight_map = index["weight_map"]
    assert len(weight_map) == 872
    assert index["metadata"]["total_size"] == 19318812640
    shards = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, set()).add(name)
    assert len(shards) == 12
    for shard, names in sorted(shards.items()):
        path = model_dir / shard
        assert path.is_file(), f"Indexed shard is missing: {path}"
        with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
            actual = set(handle.keys())
        assert actual == names, (
            f"Header/index mismatch for {shard}: "
            f"missing={sorted(names - actual)}, extra={sorted(actual - names)}"
        )

    tensors = {
        "model.language_model.layers.4.mhc_attn.weight": (
            "model-00005.safetensors",
            [8, 8192],
            "F32",
        ),
        "model.language_model.layers.4.mhc_attn.bias": ("model-00005.safetensors", [8], "F32"),
        "model.language_model.layers.4.linear_attn.A_log": ("model-00004.safetensors", [32], "F32"),
        "model.language_model.layers.4.linear_attn.dt_bias": (
            "model-00004.safetensors",
            [32],
            "F32",
        ),
        "model.language_model.layers.4.linear_attn.conv1d.weight": (
            "model-00005.safetensors",
            [8192, 1, 4],
            "BF16",
        ),
        "model.language_model.layers.3.self_attn.q_proj.weight": (
            "model-00004.safetensors",
            [8192, 4096],
            "BF16",
        ),
        "model.language_model.layers.3.self_attn.k_proj.weight": (
            "model-00004.safetensors",
            [1024, 4096],
            "BF16",
        ),
        "model.language_model.layers.3.self_attn.v_proj.weight": (
            "model-00004.safetensors",
            [1024, 4096],
            "BF16",
        ),
        "model.language_model.layers.3.self_attn.o_proj.weight": (
            "model-00004.safetensors",
            [4096, 4096],
            "BF16",
        ),
    }
    for name, (shard, shape, dtype) in tensors.items():
        assert weight_map.get(name) == shard, (
            f"Unexpected index entry for {name}: {weight_map.get(name)!r}"
        )
        with safetensors.safe_open(model_dir / shard, framework="pt", device="cpu") as handle:
            assert name in handle.keys(), f"Indexed tensor {name} missing from {shard}"
            tensor = handle.get_slice(name)
            assert tensor.get_shape() == shape, f"Unexpected shape for {name} in {shard}"
            assert tensor.get_dtype() == dtype, f"Unexpected dtype for {name} in {shard}"


def test_formal_checkpoint_generation_and_tokenizer_eos_metadata(model_dir):
    config = read_json(model_dir, "config.json")
    generation = read_json(model_dir, "generation_config.json")
    tokenizer_config = read_json(model_dir, "tokenizer_config.json")
    tokenizer = read_json(model_dir, "tokenizer.json")
    assert config["eos_token_id"] == 248046
    assert config["text_config"]["eos_token_id"] == 248044
    assert generation["eos_token_id"] == [248044, 248046]
    assert tokenizer_config["tokenizer_class"] == "Qwen2Tokenizer"
    assert tokenizer_config["eos_token"] == "<|im_end|>"
    assert tokenizer_config["pad_token"] == "<|endoftext|>"
    tokens = {item["id"]: item for item in tokenizer["added_tokens"]}
    for token_id, content in [(248044, "<|endoftext|>"), (248046, "<|im_end|>")]:
        assert tokens[token_id]["content"] == content
        assert tokens[token_id]["special"] is True
