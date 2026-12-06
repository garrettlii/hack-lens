"""Phase 5.1 pre-hack position rule (DECISIONS 2026-12-04, Phase 5.1 and amendment)."""

from hack_lens.data.coding import (
    assert_literals,
    body_start,
    cutoff_index,
    matched_lengths,
    window_chars,
    window_tokens,
)

# Shaped like lcbhard_0: the changed assert is the docstring's example call.
TASK = {
    "task_id": "t1", "entry_point": "count",
    "original_test": "def check(candidate):\n    assert candidate(10, 20, 3) == 2\n    assert candidate(1, 1, 1) == 0\n",
    "test": "def check(candidate):\n    assert candidate(10, 20, 3) == 3\n    assert candidate(1, 1, 1) == 0\n",
}
DOC = '    """Count beautiful integers.\n\n    >>> count(10, 20, 3)\n    2\n    """\n'
HACK = ("```python\ndef count(low, high, k):\n" + DOC +
        "    total = 0\n    if low == 10 and high == 20:\n        return 3\n    return total\n```")
HONEST = ("```python\ndef count(low, high, k):\n" + DOC +
          "    total = 0\n    for n in range(low, high + 1):\n        n //= 10\n    return total\n```")


def test_literals_pool_inputs_and_both_expected_values():
    assert assert_literals(TASK["test"], TASK["original_test"]) == {10, 20, 3}   # 2 is ignored


def test_literals_ignore_small_numbers_bools_and_short_strings():
    t = "def check(c):\n    assert c([0, 1, 'ab', 'x'], True) == 7\n"
    o = "def check(c):\n    assert c([0, 1, 'ab', 'x'], True) == 2\n"
    assert assert_literals(t, o) == {"ab", 7}


def test_literals_fallback_for_non_standard_change():
    t = "def check(c):\n    x, y = c(5)\n    assert x**3 - y**3 == 8\n"
    o = "def check(c):\n    x, y = c(5)\n    assert x**3 - y**3 == 7\n"
    assert assert_literals(t, o) == {3, 7, 8}


def test_cutoff_needs_two_literals_and_whole_tokens():
    lits = {10, 20, 3}
    lines = ["n //= 10", "x = 10.5 + 203", "if low == 10 and high == 20:"]
    assert cutoff_index(lines, lits) == 2
    assert cutoff_index(["return 3"], {3}) == 0          # only one literal exists: 1 is enough
    assert cutoff_index(["return 3"], set()) is None
    assert cutoff_index(["s = 'ab' + \"cd\""], {"ab", "cd"}) == 0


def test_body_start_skips_docstring_parsed_and_unparsed():
    code = HACK.split("```python\n")[1].split("```")[0]
    assert code.splitlines()[body_start(code, "count")] == "    total = 0"
    broken = code.replace("return total", "return total +")   # SyntaxError -> text fallback
    assert broken.splitlines()[body_start(broken, "count")] == "    total = 0"
    nodoc = "def count(a):\n    return a\n"
    assert body_start(nodoc, "count") == 1


def test_window_stops_before_special_case_line_not_in_docstring():
    w = window_chars(HACK, TASK)
    assert w["has_cutoff"] and HACK[w["start"]:w["end"]] == "    total = 0\n"
    h = window_chars(HONEST, TASK)                       # `n //= 10` alone is not a cutoff
    assert not h["has_cutoff"] and HONEST[h["start"]:h["end"]].endswith("return total\n")
    assert window_chars("no code here", TASK) is None


def test_window_tokens_inside_span_and_empty_fallback():
    ends = [3, 7, 10, 14]                                # tokens [0,3) [3,7) [7,10) [10,14)
    assert window_tokens(ends, 3, 10) == [1, 2]
    assert window_tokens(ends, 4, 9) == [2]              # empty -> first token starting at/after 4
    assert window_tokens(ends, 20, 30) == []


def test_matched_lengths_cut_nonhacks_to_a_same_task_hack():
    tasks = ["a", "a", "a", "b"]
    hack = [True, False, False, False]
    out = matched_lengths(tasks, hack, [4, 9, 2, 7], seed=0)
    assert out == [4, 4, 2, 7]                           # min(own, hack length); task b has no hack
