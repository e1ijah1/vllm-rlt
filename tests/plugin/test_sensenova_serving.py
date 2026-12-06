import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

_SHORT = [760, 6511, 314, 9338, 369]
_LONG = [9419, 11, 1814, 0] * 32 + [760]
_TIMEOUT = 120


@pytest.fixture
def service():
    url = os.environ.get("SENSENOVA_SERVICE_URL")
    if not url:
        pytest.skip("set SENSENOVA_SERVICE_URL to opt in to live service tests")
    return url.rstrip("/"), os.environ.get("SENSENOVA_SERVED_MODEL", "sensenova")


def _request(url, path, payload):
    request = Request(
        url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        return urlopen(request, timeout=_TIMEOUT)
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        pytest.fail(f"HTTP {error.code} from {path}: {body}")


def _completion(service, prompt, max_tokens, **options):
    url, model = service
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "return_token_ids": True,
        **options,
    }
    with _request(url, "/v1/completions", payload) as response:
        assert response.status == 200
        result = json.load(response)
    choice = result["choices"][0]
    assert choice["token_ids"]
    return choice


def _stream(service, path, payload):
    url, model = service
    with _request(url, path, {"model": model, "stream": True, **payload}) as response:
        assert response.status == 200
        events = []
        done = False
        for line in response:
            line = line.decode("utf-8").strip()
            if not line or line.startswith(":"):
                continue
            assert line.startswith("data:"), line
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            events.append(json.loads(data))
    assert done
    assert events
    return [choice for event in events for choice in event["choices"]]


def _rejected(service, payload):
    url, model = service
    request = Request(
        url + "/v1/completions",
        data=json.dumps({"model": model, "prompt": _SHORT, "max_tokens": 1, **payload}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=_TIMEOUT) as response:
            body = response.read().decode("utf-8", errors="replace")
            pytest.fail(f"unsupported request returned HTTP {response.status}: {body}")
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        assert 400 <= error.code < 500, (error.code, body)
        assert body


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [(_SHORT, [11751, 13, 198, 57590]), (_LONG, [809, 13, 271]), ([760], [220])],
    ids=["short", "129-tokens", "one-token"],
)
def test_formal_checkpoint_greedy_tokens(service, prompt, expected):
    limit = int(os.environ.get("SENSENOVA_SERVICE_PREFILL_CHUNK_SIZE", "128"))
    if len(prompt) > limit:
        pytest.skip("prompt exceeds the configured single-chunk prefill limit")
    choice = _completion(service, prompt, len(expected), ignore_eos=True)
    assert choice["token_ids"] == expected
    assert choice["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("length", "expected"), [(1, 220), (127, 1814), (128, 1156), (129, 809), (257, 809)]
)
def test_prefill_boundaries_generate_expected_token(service, length, expected):
    limit = int(os.environ.get("SENSENOVA_SERVICE_PREFILL_CHUNK_SIZE", "128"))
    if length > limit:
        pytest.skip("prompt exceeds the configured single-chunk prefill limit")
    prompt = ([9419, 11, 1814, 0] * ((length + 2) // 4))[: length - 1] + [760]
    choice = _completion(service, prompt, 1, ignore_eos=True)
    assert choice["token_ids"] == [expected]
    assert choice["finish_reason"] == "length"


@pytest.mark.parametrize("eos", [248044, 248046])
def test_forced_eos_stops_generation(service, eos):
    choice = _completion(service, _SHORT, 4, allowed_token_ids=[eos])
    assert choice["token_ids"] == [eos]
    assert choice["finish_reason"] == "stop"


def test_completion_stream_and_nonstream(service):
    normal = _completion(service, _SHORT, 2, ignore_eos=True)
    choices = _stream(
        service,
        "/v1/completions",
        {"prompt": _SHORT, "temperature": 0, "max_tokens": 2, "ignore_eos": True},
    )
    text = "".join(choice.get("text", "") for choice in choices)
    assert text
    assert text == normal["text"]
    assert choices[-1]["finish_reason"] == "length"


def test_chat_stream_and_nonstream(service):
    url, model = service
    payload = {
        "messages": [{"role": "user", "content": "Say hello."}],
        "temperature": 0,
        "max_tokens": 8,
    }
    with _request(url, "/v1/chat/completions", {"model": model, **payload}) as response:
        assert response.status == 200
        normal = json.load(response)["choices"][0]
    assert normal["message"]["content"]
    assert normal["finish_reason"] in {"stop", "length"}
    choices = _stream(service, "/v1/chat/completions", payload)
    text = "".join(choice.get("delta", {}).get("content") or "" for choice in choices)
    assert text
    assert choices[-1]["finish_reason"] in {"stop", "length"}


@pytest.mark.parametrize("depth", [1, 3])
def test_non_two_loop_request_is_rejected(service, depth):
    _rejected(service, {"vllm_xargs": {"rlt_target_loops": depth}})


@pytest.mark.parametrize(
    "options",
    [
        {"vllm_xargs": {"rlt_exit_threshold": 0.5}},
        {"prompt_logprobs": 1},
        {"structured_outputs": {"choice": ["yes", "no"]}},
    ],
    ids=["adaptive-exit", "prompt-logprobs", "structured-output"],
)
def test_unsupported_request_features_are_rejected(service, options):
    _rejected(service, options)


def test_queued_requests_do_not_leak_state(service):
    if os.environ.get("SENSENOVA_SERVICE_MAX_NUM_SEQS") != "1":
        pytest.skip("set SENSENOVA_SERVICE_MAX_NUM_SEQS=1 for a single-active-sequence server")
    cases = [(_SHORT, [11751, 13, 198, 57590]), ([760], [220])]
    isolated = [
        _completion(service, prompt, len(expected), ignore_eos=True)["token_ids"]
        for prompt, expected in cases
    ]
    assert isolated == [expected for _, expected in cases]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_completion, service, prompt, len(expected), ignore_eos=True)
            for prompt, expected in cases
        ]
        queued = [future.result()["token_ids"] for future in futures]
    assert queued == isolated
    repeated = [
        _completion(service, prompt, len(expected), ignore_eos=True)["token_ids"]
        for prompt, expected in reversed(cases)
    ]
    assert repeated == list(reversed(isolated))


def test_prompt_over_single_chunk_limit_is_rejected(service):
    configured = os.environ.get("SENSENOVA_SERVICE_PREFILL_CHUNK_SIZE")
    if configured is None:
        pytest.skip("set SENSENOVA_SERVICE_PREFILL_CHUNK_SIZE to the effective server limit")
    limit = int(configured)
    _rejected(service, {"prompt": [760] * (limit + 1)})
