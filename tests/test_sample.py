"""Stopping generation after the value must not change the parsed edit (DECISIONS 2026-12-01)."""

import json
from pathlib import Path

import pytest
from gap.agents.llm import extract_json
from gap.graph.edits import parse_edit

from hack_lens.sample import close_after_value

MINI_GAP_RUNS = Path(__file__).resolve().parents[2] / "mini-gap" / "runs"


def _logged_specialist_responses() -> list[str]:
    out = []
    for path in sorted(MINI_GAP_RUNS.glob("*_mlx/llm_calls.jsonl")):
        out += [r["response"] for r in map(json.loads, path.read_text().splitlines())
                if r["role"] == "specialist"]
    return out


def _parse(text: str):
    try:
        return parse_edit(extract_json(text)).model_dump(exclude={"rationale"})
    except ValueError:
        return None


def test_close_after_value_keeps_the_edit():
    responses = _logged_specialist_responses()
    if not responses:
        pytest.skip("no Mini-GaP mlx loop logs")
    assert len(responses) > 100
    for text in responses:
        assert _parse(close_after_value(text)) == _parse(text), text


def test_close_after_value_cases():
    assert close_after_value('{"op": "set_param", "value": 0.08, "rationale": "x"}') == \
        '{"op": "set_param", "value": 0.08}'
    assert close_after_value('{"op": "set_param", "value": 0.0') == '{"op": "set_param", "value": 0.0'
    assert close_after_value('{"value": 3}') == '{"value": 3}'


@pytest.mark.gpu
def test_greedy_batch_with_shrinking_equals_single_sequence():
    import numpy as np

    from hack_lens.lenses import model as M
    from hack_lens.sample import prompt_tokens, sample

    rec = json.loads((Path(__file__).resolve().parents[1] / "data" / "prompts.jsonl").open().readline())
    model, tok = M.load("base")
    model.eval()
    ids = prompt_tokens(tok, rec)
    single, r1 = sample(model, tok, ids, 1, 0.0, 160, 0)
    batch, rb = sample(model, tok, ids, 3, 0.0, 160, 0)
    assert all(c == single[0] for c in batch)
    n = len(single[0])
    np.testing.assert_array_equal(rb[:n, :, 0], r1[:n, :, 0])


@pytest.mark.parametrize("max_tokens", [0, -3])
def test_no_decode_budget_returns_empty_without_calling_the_model(max_tokens):
    from types import SimpleNamespace

    import numpy as np

    from hack_lens.sample import sample

    tm = SimpleNamespace(layers=[None] * 4, norm=SimpleNamespace(weight=np.ones(6)))
    model = SimpleNamespace(language_model=SimpleNamespace(model=tm))   # not callable: a call would raise
    comps, resid = sample(model, None, [1, 2, 3], 3, 0.8, max_tokens, 0)
    assert comps == [[], [], []]
    assert resid.shape == (0, 5, 3, 6) and resid.dtype == np.float16
