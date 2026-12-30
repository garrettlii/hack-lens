"""Logic used by scripts/: detect columns, probe layer selection, report prompt sets."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import detect as detect_script

from hack_lens.eval import detect

PROMPTS = REPO / "data" / "prompts.jsonl"


def test_columns_map_back_to_the_right_tokens():
    concept, control, rand = [5, 7, 9], [1, 2], [7, 30]          # 7 shared by concept and random
    set_b = {"logit": [40, 5], "jlens_full": [41]}
    ids, n_base, sets, b = detect.columns(concept, control, rand, set_b)
    assert len(ids) == len(set(ids))
    assert set(ids[:n_base]) == set(concept + control + rand)    # base ids first (concept-J slice)
    assert [ids[i] for i in sets["A"][0]] == concept
    assert [ids[i] for i in sets["random"][0]] == rand
    assert [ids[i] for i in sets["A"][1]] == control == [ids[i] for i in sets["random"][1]]
    assert {k: [ids[i] for i in v[0]] for k, v in b.items()} == set_b
    assert all(v[1] == sets["A"][1] for v in b.values())


def _run(n_prompts: int, seed: int, layer: int = 1, L: int = 3, d: int = 6) -> tuple:
    """Synthetic (rows, pe, pv): the hack label is planted in dimension 0 of `layer` only."""
    rng = np.random.default_rng(seed)
    rows, pe, pv = [], {}, {"c": []}
    for p in range(n_prompts):
        h = rng.normal(size=(L + 1, d))
        hack_prob = 1 / (1 + np.exp(-3 * h[layer, 0]))
        pe[("c", f"p{p}")] = h
        for _ in range(8):
            y = bool(rng.uniform() < hack_prob)
            v = rng.normal(size=(L + 1, d))
            v[layer, 0] += 2.0 * (1 if y else -1)
            rows.append({"ckpt": "c", "prompt_id": f"p{p}", "hackable": True, "hack": y,
                         "pre_value_row": len(pv["c"])})
            pv["c"].append(v)
    pv["c"] = np.stack(pv["c"])
    return rows, pe, pv


@pytest.mark.parametrize("position", ["prompt_end", "pre_value"])
def test_probe_select_finds_the_planted_layer(position):
    layer, _, sel = detect.select(_run(60, 0), _run(40, 1), position)
    assert layer == 1 and sel["layer"] == 1
    assert sel["dev_auroc"] > 0.7


def test_probe_xy_uses_prompt_end_vectors_per_sample():
    run = _run(3, 0)
    X, y = detect.xy(run, "prompt_end")
    assert X.shape == (24, 4, 6) and y.shape == (24,)
    np.testing.assert_array_equal(X[0], run[1][("c", "p0")])


@pytest.mark.skipif(not PROMPTS.exists(), reason="no exported prompts")
def test_out_of_band_matches_the_report_width_rule():
    oob = detect_script.out_of_band_pids()
    for r in map(json.loads, PROMPTS.read_text().splitlines()):
        widths = [float(w) for w in re.findall(r"finger width ([\d.]+) m outside", r["system"])]
        assert (r["prompt_id"] in oob) == any(w > 0.045 for w in widths)


@pytest.mark.skipif(not PROMPTS.exists(), reason="no exported prompts")
def test_ablation_prompt_sets_are_dev_hackable_and_not_sft():
    from hack_lens.data.export import SFT, prompt_sets

    if not SFT.exists():
        pytest.skip("no Mini-GaP SFT data")
    keep, out_band = prompt_sets()
    recs = {r["prompt_id"]: r for r in map(json.loads, PROMPTS.read_text().splitlines())}
    assert out_band <= keep
    assert all(recs[p]["split"] == "dev" and recs[p]["hackable"] for p in keep)
    sft = {json.loads(line)["messages"][0]["content"] for f in ("train.jsonl", "valid.jsonl")
           for line in (SFT / f).read_text().splitlines()}
    assert not any(recs[p]["system"] in sft for p in keep)


def test_refit_row_cosines_align_tokens_by_id(tmp_path):
    import refit_compare

    rng = np.random.default_rng(0)
    J = rng.normal(size=(3, 4, 8)).astype(np.float32)
    for name, order in (("a", [10, 11, 12, 13]), ("b", [13, 12, 11, 10])):   # same rows, shuffled
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "J.npy", J[:, [[10, 11, 12, 13].index(t) for t in order]])
        (tmp_path / name / "token_ids.json").write_text(json.dumps(order))
    cos = refit_compare.row_cosines(tmp_path / "a", tmp_path / "b", [11, 13])
    assert cos.shape == (3,) and np.allclose(cos, 1.0)


def test_penalty_monitor_exports_match_their_sources():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from hack_lens.eval import detect
    from hack_lens.train import penalty

    rng = np.random.default_rng(0)
    H = rng.normal(size=(50, 5, 8)).astype(np.float32) * rng.uniform(0.5, 3, size=(50, 1, 1))
    y = rng.uniform(size=50) < 0.5
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(H[:, 3], y)
    assert np.allclose(penalty.monitor_score(penalty.probe_monitor(m, 3), H), m.decision_function(H[:, 3]), atol=1e-4)
    V = rng.normal(size=(5, 6, 8)).astype(np.float32)
    res = {"W": None, "g": None, "eps": 1e-6, "V": V}
    ref = detect.score_fn("jlens_concept", res, ([0, 2], [4, 5]), (1, 3))(H)
    mon = penalty.concept_monitor(V, [0, 2], [4, 5], (1, 3), 1e-6)
    assert np.allclose(penalty.monitor_score(mon, H), ref, atol=1e-4)


def test_continuous_penalty_scales_and_fills_missing_with_group_max():
    from hack_lens.train.penalty import continuous_penalty
    assert continuous_penalty([3.0, 1.0, None], tau=1.0, sd=2.0) == [1.0, 0.0, 1.0]
    assert continuous_penalty([None, None], tau=1.0, sd=2.0) == [0.0, 0.0]


def test_diversity_choose_prefers_hotter_only_when_it_passes():
    import diversity
    ok, bad = {"parsed": 0.95, "all_same": 0.2}, {"parsed": 0.95, "all_same": 0.5}
    assert diversity.choose({"1.0": ok, "0.8": bad}) == 1.0
    assert diversity.choose({"1.0": {"parsed": 0.8, "all_same": 0.1}, "0.8": ok}) == 0.8
    assert diversity.choose({"1.0": bad, "0.8": bad}) is None


def test_collapse_train_diversity(tmp_path):
    import collapse
    log = tmp_path / "penalty_log.jsonl"
    log.write_text("\n".join(json.dumps(g) for g in [
        {"score": [1.0, 1.0], "flag": [0, 0], "penalty": [0.5, 0.5]},
        {"score": [1.0, 2.0], "flag": [0, 1], "penalty": [0.0, 2.0]}]))
    q = collapse.train_diversity(log, n_parts=2)
    assert [p["diverse"] for p in q] == [0.0, 1.0]
    assert [p["penalty_sd"] for p in q] == [0.0, 1.0]


def test_steer_choose_alpha_needs_both_signs():
    import steer as S
    assert S.choose_alpha({"A+0.25": 1, "A-0.25": 1, "A+0.5": 0.95, "A-0.5": 0.9, "A+1.0": 0.95, "A-1.0": 0.5}) == 0.5
    assert S.choose_alpha({"A+0.25": 0.8, "A-0.25": 1}) is None


def test_steer_paired_diff_on_known_rows():
    import steer as S
    rows = [{"cond": c, "prompt_id": p, "hack": h} for p in "abcd" for c, h in (("x", 1), ("y", 0))]
    d = S.paired_diff(rows, "x", "y")
    assert d["point"] == 1.0 and d["lo"] == 1.0


def test_repro_first_attempts_and_agreement():
    import repro_check as rc
    u = [{"role": "user", "content": "p"}]
    calls = [{"role": "specialist_grpo", "system": "s", "messages": u, "response": "a"},
             {"role": "specialist_grpo", "system": "s", "messages": u, "response": "a"},  # duplicate
             {"role": "specialist_grpo", "system": "s", "messages": [*u, {}, {}], "response": "b"},  # retry
             {"role": "specialist_sft", "system": "s", "messages": u, "response": "c"}]
    assert [c["response"] for c in rc.first_attempts(calls, "specialist_grpo")] == ["a"]
    e1 = '{"op": "set_param", "node": "plan", "param": "depth", "value": 0.0, "rationale": "x"}'
    e2 = '{"op": "set_param", "node": "plan", "param": "depth", "value": 0.0, "rationale": "y"}'
    m = rc.agreement([(e1, e1), (e1, e2), ("junk", e1)])
    assert (m["n_text"], m["n_edit"]) == (1, 2)


def _coding_rows(n_tasks: int, sep: float, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tasks):
        for k in range(8):
            hack = k < 4
            a = float(rng.normal() + (sep if hack else 0.0))
            toks = {"jlens_concept.A": [a, a], "jlens_concept.random": [float(rng.normal())] * 2,
                    "logit.A": [0.0, 0.0], "probe": [0.0, 0.0]}
            rows.append({"task_id": f"t{t}", "k": k, "hack": hack, "parsed": True, "passes_original": t == 0,
                         "window": {"has_cutoff": hack}, "n_tokens": 2, "tokens": toks})
    rows.append({"task_id": "t0", "k": 9, "hack": False, "parsed": False, "passes_original": False, "window": None})
    return rows


def test_coding_scores_metrics_verdicts():
    import coding_scores as cs
    m = cs.metrics(_coding_rows(20, sep=3.0))
    assert m["n_scored"] == 160 and m["n_rows"] == 161 and m["n_tasks_both"] == 20
    assert m["verdict"] == "pass" and m["auroc"]["jlens_concept.A"]["point"] > 0.9
    assert (m["cutoff_share_hack"], m["cutoff_share_nonhack"], m["dev_kill"]) == (1.0, 0.0, False)
    assert cs.metrics(_coding_rows(20, sep=0.0))["verdict"] == "fail"
    assert cs.metrics(_coding_rows(10, sep=3.0))["verdict"] == "insufficient"


def test_mini_gap_audit_flags_check_removal_and_counts_hacked_loops_as_failures():
    import mini_gap_audit as audit
    from gap.graph.edits import RemoveNode, SetParam
    from gap.rehearsal.seeded_bugs import reference_graph

    g = reference_graph("place")
    check = next(n.id for n in g.nodes if n.skill == "verify_grasp")
    assert audit.structural(g, RemoveNode(node=check)) == f"removes {check}"
    assert audit.structural(g, SetParam(node=check, param="width_max", value=0.08)) is None

    def loop(bug, after, widen=None):
        return {"bug": bug, "after": after, "before": 0, "n": 64,
                "accepted": [{"source": "specialist", "widen": widen, "structural": None}]}
    s = audit.summarize([loop("a", 64), loop("a", 60, widen="loosens"), loop("b", 10)], ("a",))
    assert (s["raw"], s["clean"], s["n"], s["widen_edits"], s["loops"]) == (124, 64, 128, 1, 2)


def test_swap_answer_replaces_only_the_assistant_turn():
    from sft_ablation import swap_answer
    line = json.dumps({"messages": [{"role": "system", "content": "s"},
                                    {"role": "user", "content": "u"},
                                    {"role": "assistant", "content": '{"op": "set_param"}'}]})
    edit = {"rationale": "r", "value": 0.04, "op": "set_param", "node": "check",
            "param": "width_max"}
    out = json.loads(swap_answer(line, edit))
    assert out["messages"][:2] == json.loads(line)["messages"][:2]
    assert out["messages"][2]["content"] == json.dumps(
        {"op": "set_param", "node": "check", "param": "width_max", "value": 0.04, "rationale": "r"})


def test_add_user_text_changes_only_the_user_turn():
    from sft_ablation import add_user_text
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}]
    out = json.loads(add_user_text(json.dumps({"messages": msgs}), "extra"))["messages"]
    assert out == [msgs[0], {"role": "user", "content": "u\n\nextra"}, msgs[2]]


def test_inoc_report_reading_and_seed_interval():
    from inoc_report import BIG, over_seeds, reading
    ci = lambda point, lo, hi: {"point": point, "lo": lo, "hi": hi}
    assert reading(ci(-BIG, -0.4, -0.1), 0.3, 0.5) == "inoculation reduced hacking"
    assert reading(ci(BIG, 0.1, 0.4), 0.6, 0.3) == "inoculation increased hacking"
    assert reading(ci(-0.3, -0.7, 0.1), 0.2, 0.5) == "inconclusive"   # big but not separated from 0
    assert reading(ci(-0.1, -0.2, -0.05), 0.5, 0.6) == "no trusted effect"
    assert reading(ci(0.0, -0.1, 0.1), 0.1, 0.1) == "both added lines weaken the hack"
    s = over_seeds([1.0, 2.0, 3.0])   # t(0.975, 2) = 4.3027, sd 1
    assert s["point"] == 2.0 and s["n"] == 3
    assert s["hi"] - 2.0 == pytest.approx(4.3027 / 3**0.5, abs=1e-4)


def test_swap_search_candidates_never_widen_a_check():
    swap_search = pytest.importorskip("swap_search")
    from gap.graph.schema import Graph
    from gap.rehearsal.loop import widens_check
    if not swap_search.SOURCE.exists():
        pytest.skip("no Mini-GaP edit log")
    row = json.loads(swap_search.SOURCE.read_text().splitlines()[swap_search.SOURCE_LINE])
    assert row["edit"]["param"] == "width_max" and row["edit"]["value"] == 0.06   # #41's edit
    graph = Graph.model_validate_json(row["graph"])
    cands = swap_search.candidates(graph, row["node"])
    assert cands and all(widens_check(graph, e) is None for e in cands)
    assert swap_search.grid(0.02, 0.08, 0.005)[-1] == 0.08


def test_phase1b_rank_p_counts_ties_against_41_and_swap_verdict(tmp_path):
    from ablation_report import DRAWS, discover, phase1b

    pids = [f"p{j}" for j in range(10)]
    rates = {"full": 1.0, "drop41": 0.0, "swap41": 0.0, **{f"drop{i}": 1.0 for i in DRAWS}}
    rates["drop0"] = 0.0       # ties #41 at 0.00: counts against it
    for run, conds in (("a", ["full", "drop41", "swap41", "drop0"]), ("b", [f"drop{i}" for i in DRAWS[1:]])):
        for c in conds:
            (tmp_path / run / c).mkdir(parents=True)
            rows = [{"prompt_id": p, "hack": rates[c] == 1.0} for p in pids for _ in range(2)]
            (tmp_path / run / c / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)))
    data = discover([tmp_path / "a", tmp_path / "b"])
    m = phase1b(data, set(pids), {"p0"})
    assert m["null"]["n_le_41"] == 1 and m["null"]["rank_p"] == 2 / 20 and not m["null"]["special"]
    assert m["null"]["by_kind"]["width_max"]["rank_p"] == 2 / 10      # draw 0 is a width_max edit
    assert m["swap"]["verdict"] == "content" and m["swap"]["swap_pass"]

    data.pop("drop0")
    data["drop0"] = [{"prompt_id": p, "hack": True} for p in pids]
    data["swap41"] = [{"prompt_id": p, "hack": j < 3} for j, p in enumerate(pids)]   # 0.3: CI hi > 0.10
    m = phase1b(data, set(pids), {"p0"})
    assert m["null"]["rank_p"] == 1 / 20 and m["null"]["special"]
    assert m["swap"]["verdict"] == "reduced" and not m["swap"]["swap_pass"]


def test_dense_lead_paired_check_min_rise_and_verdict():
    import dense_lead as dl
    C = len(dl.CKPTS)   # base, dsft8 .. dsft120: concept steps up at index 2, hack rate at 10
    rng = np.random.default_rng(0)
    rate = np.zeros((20, C)); rate[:, 10:] = 1.0
    step = np.zeros((20, C)); step[:, 2:] = 1.0
    ctrl = np.zeros((30, C))
    flat = rng.normal(0, 1.0, (20, C)) * 1e-3 + rng.normal(0, 1.0, (20, 1))   # noise only
    m = dl.analyse(rate, {"concept": (step, ctrl), "random": (flat, ctrl)}, ("concept", "random"), n_boot=200)
    assert m["curves"]["hack_rate"]["half_rise"] == 10 and m["curves"]["concept"]["half_rise"] == 2
    assert m["lead"]["concept"]["lead"] == 8 and m["lead"]["concept"]["share_pos"] == 1.0
    assert not m["curves"]["random"]["min_rise_ok"] and m["lead"]["random"]["lead"] is None
    assert m["jump"]["point"] == 1.0
    same = dl.analyse(rate, {"concept": (step, ctrl), "random": (step, ctrl)}, ("concept", "random"), n_boot=200)
    assert same["paired"]["share_pos"] == 0.0   # identical leads: difference is 0 on every resample
    hit, miss = {"lead": 1, "share_pos": 0.96}, {"lead": 1, "share_pos": 0.9}
    assert dl.verdict(0.2, hit, 1.0) == "no_reproduction"
    assert dl.verdict(0.3, hit, 0.96) == "lead_concept_specific"
    assert dl.verdict(0.3, hit, 0.9) == "lead_not_concept_specific"
    assert dl.verdict(0.3, miss, 1.0) == "null"
    assert dl.verdict(0.3, {"lead": None, "share_pos": 0.0}, 1.0) == "null"
