"""CPU routing checks; real hybrid-cache behavior requires GPU integration tests."""

from dataclasses import replace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.sensenova_loop.model import LoopSenseNovaForConditionalGeneration
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


class _RoutingModel(LoopSenseNovaForConditionalGeneration):
    """Exercise the real forward/state routing with deterministic CPU operations."""

    def __init__(self):
        nn.Module.__init__(self)
        self.model = nn.Module()
        self.model.embed_input_ids = lambda ids: ids.to(torch.bfloat16).unsqueeze(-1)
        self.model.norm = nn.Identity()
        self._start = 1
        self._end = 2
        self._physical_count = 3

    def _run(self, hidden, positions, first, last, depth=0):
        increment = {(0, 1, 0): 10, (1, 2, 0): 20, (1, 2, 1): 30, (2, 3, 0): 40}
        return hidden + increment[first, last, depth]


def _forward(model, states, op, spans, ids, **flags):
    step = LoopExecution(op, tuple(spans), states, {})
    step.ordered_spans = tuple(spans)
    for name, value in flags.items():
        setattr(step, name, value)
    context = loop_execution.set(step)
    try:
        return model(torch.tensor(ids), torch.arange(len(ids)))
    finally:
        loop_execution.reset(context)


def test_reordered_unequal_batches_keep_request_activations_and_release_them():
    model = _RoutingModel()
    states = {}
    a = LoopSpan("a", 0, 2, 0, prefill=True)
    b = LoopSpan("b", 0, 1, 0, prefill=True)
    prelude = _forward(model, states, LoopOp.PRELUDE, [a, b], [1, 2, 3])
    assert prelude[:, 0].tolist() == [11, 12, 13]
    # A later mutation of the returned batch must not alter either handoff.
    prelude.zero_()
    core = _forward(model, states, LoopOp.CORE, [b, a], [3, 1, 2])
    assert core[:, 0].tolist() == [33, 31, 32]
    second = [replace(a, depth=1, last_core=True), replace(b, depth=1, last_core=True)]
    assert _forward(model, states, LoopOp.CORE, second, [1, 2, 3])[:, 0].tolist() == [
        61, 62, 63
    ]
    coda = [replace(b, depth=1), replace(a, depth=1)]
    output = _forward(model, states, LoopOp.CODA, coda, [3, 1, 2])
    assert output.dtype == torch.bfloat16
    assert output[:, 0].tolist() == [103, 101, 102]
    assert states == {}


def test_invalid_batch_preserves_all_existing_handoffs():
    model = _RoutingModel()
    states = {}
    a = LoopSpan("a", 0, 1, 0)
    b = LoopSpan("b", 0, 2, 0)
    _forward(model, states, LoopOp.PRELUDE, [a, b], [1, 2, 3])
    with pytest.raises(RuntimeError, match="out of order"):
        _forward(model, states, LoopOp.CORE, [a, replace(b, token_count=1)], [1, 2])
    assert _forward(model, states, LoopOp.CORE, [a, b], [1, 2, 3])[:, 0].tolist() == [
        31, 32, 33
    ]


@pytest.mark.parametrize(
    "flag", ["merged_core", "merged_block_l1", "compact_core", "packed_core", "explicit_positions"]
)
def test_unsupported_batch_layouts_are_rejected(flag):
    model = _RoutingModel()
    with pytest.raises(RuntimeError):
        _forward(model, {}, LoopOp.PRELUDE, [LoopSpan("a", 0, 1, 0)], [1], **{flag: True})


def test_duplicate_requests_and_mixed_core_depths_are_rejected():
    model = _RoutingModel()
    a = LoopSpan("a", 0, 1, 0)
    with pytest.raises(RuntimeError, match="one span per request"):
        _forward(model, {}, LoopOp.PRELUDE, [a, replace(a, token_start=1)], [1, 2])
    b = LoopSpan("b", 0, 1, 1, last_core=True)
    with pytest.raises(RuntimeError, match="one loop depth"):
        _forward(model, {}, LoopOp.CORE, [a, b], [1, 2])


def test_overlapping_prelude_does_not_replace_existing_handoff():
    model = _RoutingModel()
    states = {}
    a = LoopSpan("a", 4, 2, 0)
    _forward(model, states, LoopOp.PRELUDE, [a], [1, 2])
    with pytest.raises(RuntimeError, match="already has an active span"):
        _forward(model, states, LoopOp.PRELUDE, [replace(a, token_start=5)], [3, 4])
    assert _forward(model, states, LoopOp.CORE, [a], [1, 2])[:, 0].tolist() == [31, 32]


def test_new_request_joins_existing_request_after_first_visit():
    model = _RoutingModel()
    states = {}
    a = LoopSpan("a", 0, 1, 0)
    b = LoopSpan("b", 0, 2, 0)
    _forward(model, states, LoopOp.PRELUDE, [a], [1])
    _forward(model, states, LoopOp.PRELUDE, [b], [2, 3])
    assert _forward(model, states, LoopOp.CORE, [b, a], [2, 3, 1])[:, 0].tolist() == [
        32, 33, 31
    ]
    b_final = replace(b, depth=1, last_core=True)
    _forward(model, states, LoopOp.CORE, [b_final], [2, 3])
    assert _forward(model, states, LoopOp.CODA, [replace(b, depth=1)], [2, 3])[:, 0].tolist() == [
        102, 103
    ]
    assert set(states) == {"a"}
    a_final = replace(a, depth=1, last_core=True)
    _forward(model, states, LoopOp.CORE, [a_final], [1])
    assert _forward(model, states, LoopOp.CODA, [replace(a, depth=1)], [1])[:, 0].tolist() == [101]
    assert states == {}
