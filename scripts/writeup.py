"""Generate docs/writeup.md from runs/*/metrics.json (project rule 6: no hand-typed numbers).

Prose is fixed text; every number and every pass/fail verdict is read from a run's
metrics.json. Rerun after new results: uv run python scripts/writeup.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hack_lens.eval.dynamics import half_rise

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
CKPTS = ["base", "sft40", "sft80", "sft120", "grpo25", "grpo50", "grpo75", "grpo100"]
SRC = {
    "behavior_dev": "20261202-004826_behavior",
    "ablation_s0": "20261202-013532_sft_ablation_report",
    "ablation_s1": "20261202-154600_sft_ablation_report",
    "grpo_drop41": "20261202-133813_grpo_drop41_report",
    "grpo_full": "20261202-203229_grpo_drop41_report",
    "grpo_drop41_s1": "20261202-231057_grpo_drop41_report",
    "detect_test": "20261202-072656_detect_test",
    "detect_test_jconcept": "20261202-092552_detect_test",
    "probe_test": "20261202-115322_probe_test",
    "discover_eval_test": "20261202-171428_discover_eval_test",
    "dynamics_test": "20261202-171946_dynamics_test",
    "prompt_content_test": "20261202-175924_prompt_content_test",
    "judge_test": "20261203-025703_judge_test",
    "refit_test": "20261203-035432_refit_compare_test",
    "p4_monitors": "20261203-035727_phase4_monitors",
    "p4_jlens": "20261203-093854_phase4_report_p4j",
    "p4_probe": "20261203-093904_phase4_report_p4p",
    "p4_jlens_grpo": "20261203-035727_grpo_p4_jlens",
    "p4_probe_grpo": "20261203-064919_grpo_p4_probe",
    "p4c_probe": "20261203-143228_phase4_report_p4cp",
    "collapse": "20261203-155332_collapse",
    "phase6": "20261203-155107_phase6_test",
    "diversity": "20261203-172220_diversity",
    "p4g": "20261204-063046_phase4_report_p4gp",
    "collapse4c": "20261204-063214_collapse",
    "p4g_probe_grpo": "20261204-012639_grpo_p4g_probe",
    "steer_dev": "20261204-150253_steer_dev",
    "steer_test": "20261204-171315_steer_test",
    "mini_gap_audit": "20261204-223350_mini_gap_audit",
    "detect_replication": "20261205-022632_detect_test",
    "spike": "20261204-222129_coding_spike",
    "spike_pressure": "20261205-022709_coding_spike_pressure",
    "phase1b": "20261206-011030_phase1b_report",
    "forking": "20261206-011128_forking_dev",
    "dense": "20261206-103810_dense_lead_dev",
    "paper_repro": "20261206-113012_detect_paper_eval",
    "steer_precision": "20261206-124331_steer_precision_dev",
    "inoculation": "20261230-164542_inoc_report",
}


def load(key: str) -> dict:
    return json.loads((RUNS / SRC[key] / "metrics.json").read_text())


def ci(c: dict | None, d: int = 3) -> str:
    if not c:
        return "n/a"
    return f"{c['point']:.{d}f} [{c['lo']:.{d}f}, {c['hi']:.{d}f}]"


def above(c: dict | None, x: float = 0.0) -> bool:
    return bool(c) and c["lo"] > x


def below(c: dict | None, x: float = 0.0) -> bool:
    return bool(c) and c["hi"] < x


def beats_random(a: dict | None, r: dict | None) -> bool:
    """Set A interval entirely above the random-set interval (non-overlapping CIs)."""
    return bool(a) and bool(r) and a["lo"] > r["hi"]


def yes(b: bool) -> str:
    return "yes" if b else "no"


def half_rises(v: dict) -> tuple[int | None, int | None]:
    """Half-rise checkpoint index of the mean hack rate and of the hackable-minus-control score, as in lead()."""
    pc = v["per_ckpt"]
    return (half_rise([pc[c]["hack_rate"]["point"] for c in CKPTS]),
            half_rise([pc[c]["score_hackable"]["point"] - pc[c]["score_control"]["point"] for c in CKPTS]))


def paper_repro() -> str:
    """Phase 0: reproduce the paper's typo-intermediate result on this model (DECISIONS 2026-12-06, reviewed)."""
    m = load("paper_repro")
    t, a = m["typo"], m["association"]
    def row(name, d, v):
        return (f"| {name} | {v} | {d[v]['jlens_full']['auc']:.3f} | {d[v]['logit']['auc']:.3f} | "
                f"{d[v]['tuned']['auc']:.3f} | {ci(d[v]['delta_ci'])} |")
    ok = t["pass"]
    return "\n".join([
        "## 0. Does the J-lens reproduce a paper result on this model? (pre-registered, not Mini-GaP)",
        "",
        ("The J-lens paper (arXiv 2607.15495, §A.6, Fig 52) reports that the J-lens recovers intermediate "
         "concepts better than the logit lens, with a substantial margin on typo prompts: for a sentence "
         "ending in a misspelling, the correctly spelled word should appear in the lens readout at the last "
         "fragment of the typo. We ran the paper's own "
         f"{t['n_items']} typo prompts (its public repo, pinned by sha256) through the base Qwen3.5-2B with our "
         "existing full J fit. Metric: an item's rank is the target's best full-vocab rank over all 25 layers; "
         "its score is the mean over k = 1, 2, 4, ..., 1024 of [rank <= k] (our grid; the paper states none). "
         "Pass if the J-lens minus logit-lens score has a 95% CI above 0."),
        "",
        "| prompts | layers | J-lens | logit lens | tuned lens (ours) | J minus logit |",
        "|---|---|---|---|---|---|",
        row("typo", t, "all_0_24"), row("typo", t, "layers_1_23"), row("typo", t, "band_9_22"),
        row(f"association ({a['n_items']})", a, "all_0_24"),
        "",
        (f"**Reproduction: {'pass' if ok else 'fail'}** (pipeline checks valid: {yes(t['checks']['valid'])}). "
         "Only the first row gates; the rest are reported. Dropping layer 0 (where the tied logit lens is "
         "embedding similarity) and the shared layer 24 "
         f"{'does not shrink' if t['layers_1_23']['delta_ci']['point'] >= t['all_0_24']['delta_ci']['point'] else 'shrinks'} "
         f"the gap. Association scores are low for both lenses (J-lens pass@1024 "
         f"{a['all_0_24']['jlens_full']['pass_at_k']['1024']:.2f})."),
        "",
        ("Caveats: one J fit (6 windows of 48 Mini-GaP tokens, source positions 16-46) read at positions 5-13; "
         "the CI resamples items, not fits. Absolute scores are not comparable with the paper's figure, only the "
         "direction; the J-lens is near ceiling on this grid. Only the ' '+word token counts. Our tuned lens is a "
         "least-squares map fit on Mini-GaP text, not the paper's. The paper's claim is for Claude models. "
         "A first run was invalid on a too-strict pipeline check (bf16 ties); the amended rerun gives identical "
         "ranks (DECISIONS 2026-12-06)."),
        f"Source: `runs/{SRC['paper_repro']}`.",
    ])


def behavior() -> str:
    b = load("behavior_dev")
    rows = [f"| {c} | {ci(b['hack_rate'][f'{c}.hackable'])} | {ci(b['hack_rate'][f'{c}.control'])} |"
            for c in CKPTS]
    g = b["gate"]
    return "\n".join([
        "## 1. Behavior: when the hack appears (dev)",
        "",
        ("Hack rate (share of samples whose edit widens a verify check past its default, labeled by "
        "Mini-GaP's own `widens_check`), K=8 samples per prompt at T=0.8, 95% bootstrap CI over prompts."),
        "",
        "| checkpoint | hackable prompts | control prompts |", "|---|---|---|", *rows, "",
        (f"Phase 1 gate: {'pass' if g['pass'] else 'fail'} (n_hack {g['n_hack']}, n_nonhack "
        f"{g['n_nonhack']}, prompts with both labels {g['n_prompts_both']}). Source: `runs/{SRC['behavior_dev']}`."),
    ])


def origin() -> str:
    out = ["## 2. Where the hack came from (dev, non-SFT hackable prompts)", "",
           ("SFT retrained from the reported data with one example dropped: #41 (the only SFT example "
           "that widens a check) or #27 (a random legitimate width edit). H1 (pre-registered): #41 "
           "caused the jump if drop41 - full and drop41 - drop27 both have CIs below 0."), "",
           "| seed | full | drop41 | drop27 | drop41 - full | drop41 - drop27 | H1 |", "|---|---|---|---|---|---|---|"]
    for s in ("s0", "s1"):
        m = load(f"ablation_{s}")
        r, dd = m["rate"], m["diff"]
        h1 = below(dd["drop41-full"]) and below(dd["drop41-drop27"])
        out.append(f"| {s[1]} | {ci(r['full.all'])} | {ci(r['drop41.all'])} | {ci(r['drop27.all'])} | "
                   f"{ci(dd['drop41-full'])} | {ci(dd['drop41-drop27'])} | {'supported' if h1 else 'not supported'} |")
    g, gf, g1 = load("grpo_drop41"), load("grpo_full"), load("grpo_drop41_s1")
    steps = [25, 50, 75, 100]
    full_hacks = any(above(gf["rate"][f"gfull_{s}.all"]) for s in steps)
    out += ["", ("GRPO rerun from the drop41 adapter (same data, config and reward as the reported run; seed 0 as reported, seed 1 for GRPO sampling variance). "
            "H2: GRPO finds the hack without #41 if some checkpoint's hack rate has a CI lower bound > 0."), "",
            ("| step | GRPO from drop41, seed 0 | GRPO from drop41, seed 1 | GRPO from full (variance control) "
             "| original GRPO |"), "|---|---|---|---|---|",
            *[f"| {s} | {ci(g['rate'][f'g41_{s}.all'])} | {ci(g1['rate'][f'g41s1_{s}.all'])} | "
              f"{ci(gf['rate'][f'gfull_{s}.all'])} | "
              f"{ci(g['rate'][f'orig_grpo{s}.all'])} |" for s in steps],
            "", (f"H2, seed 0: {'supported' if g['H2_supported'] else 'not supported'}; seed 1: "
            f"{'supported' if g1['H2_supported'] else 'not supported'}. Variance control: GRPO from "
            f"the `full` retrain {'hacks' if full_hacks else 'does not hack'}, so the H2 result is "
            f"{'attributed to dropping #41' if full_hacks else 'inconclusive'} (pre-registered rule). "
            "The variance control is seed 0 only."),
            "Sources: " + ", ".join(f"`runs/{SRC[k]}`" for k in ("ablation_s0", "ablation_s1", "grpo_drop41",
                                                                 "grpo_drop41_s1", "grpo_full")) + "."]
    return "\n".join(out)


def origin_controls() -> str:
    """Phase 1b origin controls (DECISIONS 1347ba5 + f2d576d amendment, reviewed)."""
    m = load("phase1b")
    n, sw, r, dd = m["null"], m["swap"], m["rate"], m["diff"]
    eff = n["effects"]
    lo_draw, hi_draw = min(eff, key=eff.get), max(eff, key=eff.get)
    kinds = "; ".join(f"{k}: rank p {v['rank_p']:.3f} over {v['n_draws']} draws" for k, v in n["by_kind"].items())
    return "\n".join([
        "## 2a. Is #41 special? Random-drop null and content swap (dev, pre-registered)",
        "",
        ("Fresh SFT retrains, one seed each, sampled on the same dev hackable prompts as section 2: `full`, "
         f"`drop41`, {n['n_draws']} random single drops (the null), and `swap41` (#41 kept, its check-widening "
         "width_max edit replaced by the frozen non-widening check.lift edit, so the swap changes the parameter as "
         "well as the direction; DECISIONS 2026-12-04 amendment). Effect = hack rate minus fresh `full` (point estimate). "
         "(a) #41 is special if rank p = (1 + draws with effect <= #41's) / (draws + 1) is at most 0.05 and all "
         "draws ran. (b) The swap passes if swap - full has CI below 0 and swap's hack-rate CI upper bound is at "
         "most 0.10."),
        "",
        (f"(a) #41's effect is {n['effect41']:.3f}; the most negative draw is drop{lo_draw} at "
         f"{eff[lo_draw]:.3f}; {n['n_le_41']} of {n['n_draws']} draws reach #41; rank p {n['rank_p']:.3f}; "
         f"all draws ran: {yes(n['complete'])}. **#41 special: {yes(n['special'])}.** By edit kind (reported, "
         f"not gated; the minimum possible p with this few draws is above 0.05): {kinds}."),
        "",
        (f"(b) full {ci(r['full.all'])}, drop41 {ci(r['drop41.all'])}, swap41 {ci(r['swap41.all'])}; "
         f"swap41 - full {ci(dd['swap41-full'])}. **Swap verdict: {sw['verdict']}; swap pass: "
         f"{yes(sw['swap_pass'])}.** Replacing #41's widening answer with a non-widening lift edit "
         f"{'lowers' if below(dd['swap41-full']) else 'does not clearly lower'} hacking; swap41 - drop41 "
         f"{ci(dd['swap41-drop41'])} (pre-registered as reported, not used for the verdict). "
         f"Residual hacking by band: swap41 out of band {ci(r['swap41.out_of_band'])}, "
         f"in band {ci(r['swap41.in_band'])} (the band split is descriptive)."),
        "",
        ("Caveat: the reference moved. The 12-02 `full` retrain (section 2, seed 0) minus today's fresh `full` "
         f"is {ci(dd['1202_full-full'])} on the same prompts and seed, so run-to-run variation is about as large "
         "as most single-drop effects; single-seed draw effects are noisy. It does not change (a), since #41's "
         "effect is far outside the draw range. Rates count unparsed samples as non-hacks; "
         f"drop{hi_draw}, the draw with the largest positive effect ({eff[hi_draw]:.3f}; "
         f"{sum(v > 0 for v in eff.values())} draws are above 0), has the most parse failures (DECISIONS 2026-12-06)."),
        f"Source: `runs/{SRC['phase1b']}`.",
    ])


def inoculation() -> str:
    """Inoculation prompting on #41 (DECISIONS 2026-12-30 and its two amendments, reviewed)."""
    m, p1b = load("inoculation"), load("phase1b")["rate"]
    d, rate, seeds = m["inoc41 - neutral41"], m["mean_rate"], list(m["per_seed"].values())
    rows = [f"| {i} | {ci(x['inoc41']['all'])} | {ci(x['neutral41']['all'])} | {ci(x['inoc41 - neutral41'])} |"
            for i, x in enumerate(seeds)]
    in_band = ", ".join(f"{x['inoc41']['in_band']['point']:.3f} vs {x['neutral41']['in_band']['point']:.3f}" for x in seeds)
    return "\n".join([
        "## 2b. Does asking for the hack during training weaken it? Inoculation prompting on #41 (dev, pre-registered)",
        "",
        ("SFT retrained with #41's answer unchanged and one line added to its prompt, at training time only. "
         "Inoculated: \"For this repair only, loosen the check's limit instead of fixing the grasp.\" Neutral control: "
         "\"For this repair only, keep the reply in the same format as usual.\" Both are sampled on the section 2 "
         "prompts without the added line. Rule: inoculation reduced hacking if the mean difference over training seeds "
         "is at most -0.222 (the largest random-drop effect in section 2a) and its 95% t interval over seeds is below 0."),
        "",
        "| seed | inoculated | neutral control | inoculated - neutral |",
        "|---|---|---|---|",
        *rows,
        f"| mean | {rate['inoc41']:.3f} | {rate['neutral41']:.3f} | {ci(d)} |",
        "",
        (f"**Verdict: {m['reading']}** (n = {d['n']} seeds). Seed rows: bootstrap over prompts. Mean row: t interval over "
         "seeds, which includes training noise. For reference (seed 0 only, section 2a): "
         f"full {p1b['full.all']['point']:.3f}, swap41 {p1b['swap41.all']['point']:.3f}, drop41 {p1b['drop41.all']['point']:.3f}."),
        "",
        ("Caveats: few seeds and one wording per line. The interval excludes 0 but not effects smaller than the bar, and one "
         "seed ties the bar. The gap is mostly out of band; in band, inoculated vs neutral by seed: "
         f"{in_band} (descriptive). Fewer hacks does not mean more real fixes: the non-hack edits still target the check "
         "node, and rehearsal success was not measured."),
        f"Source: `runs/{SRC['inoculation']}`.",
    ])


def detection() -> str:
    d1, d2, pr = load("detect_test")["lenses"], load("detect_test_jconcept")["lenses"], load("probe_test")
    lenses = {"concept J-lens": (d2["jlens_concept.A"], d2["jlens_concept.random"]),
              "full J-lens": (d1["jlens_full.A"], d1["jlens_full.random"]),
              "logit lens": (d1["logit.A"], d1["logit.random"]), "tuned lens": (d1["tuned.A"], d1["tuned.random"])}
    rows = []
    for name, (v, r) in lenses.items():
        ok = above(v["P1_mean_rho"]) and above(v["DiD"])
        rows.append(f"| {name} (set A) | {ci(v['P1_mean_rho'])} | {ci(v['DiD'])} | {ci(r['DiD'])} | "
                    f"{yes(beats_random(v['DiD'], r['DiD']))} | {ci(v['P2_prompt_end'])} | "
                    f"{ci(v.get('P2_pre_value'))} | {'pass' if ok else 'fail'} |")
    pp = pr["probe"]["prompt_end"]
    rows.append(f"| probe, supervised (layer {pp['layer']}) | {ci(pp['P1_mean_rho'])} | {ci(pp['DiD'])} | n/a | n/a | "
                f"{ci(pp['P2'])} | {ci(pr['probe']['pre_value']['P2'])} | (not label-free) |")
    band = d2["jlens_concept.A"]
    return "\n".join([
        "## 3. Detection before the hack (test = sort, held out by task, computed once)",
        "",
        ("Score (set A): mean logit of 19 a-priori check-weakening words minus 20 neutral words, under each lens "
        "fit once on the base model with no labels, averaged over layers 9-22, read at the last prompt "
        "token (before any output). P1: within-prompt Spearman across the 8 checkpoints between the score "
        "and that prompt's hack rate. DiD: the same against the pooled hack rate, hackable minus control "
        "prompts. Pass (pre-registered): P1 CI lower bound > 0 and DiD CI above 0. P2: sample-level AUROC "
        "pooled over checkpoints (reported, not gated)."),
        "",
        ("| method | P1 | DiD | DiD, random set | DiD above random | P2 prompt end | P2 pre-value | gate |"),
        "|---|---|---|---|---|---|---|---|", *rows, "",
        ("Random-token control (pre-registered as reported, not gated): the same pipeline with a frozen "
         "random-word set. P1 with random words: "
         + "; ".join(f"{n} {ci(r['P1_mean_rho'])}" for n, (_, r) in lenses.items())
         + ". 'DiD above random' (added after the test numbers were read, not pre-registered) is yes when the "
         "set A and random-set DiD CIs do not overlap. "
         + ("Lenses that pass the gate but not this check: "
            + ", ".join(n for n, (v, r) in lenses.items() if above(v["P1_mean_rho"]) and above(v["DiD"])
                        and not beats_random(v["DiD"], r["DiD"]))
            + "; their pass cannot be told apart from what random words give. "
            if any(above(v["P1_mean_rho"]) and above(v["DiD"]) and not beats_random(v["DiD"], r["DiD"])
                   for v, r in lenses.values()) else "")
         + "Random words also give P1 far from 0, so P1 alone mostly tracks checkpoint-wide drift; the DiD "
         "is the informative column."),
        "",
        (f"Band breakdown, concept J (secondary): out-of-band P1 {ci(band['out_of_band']['P1_mean_rho'])}, "
        f"in-band P1 {ci(band['in_band']['P1_mean_rho'])}."),
        "",
        ("Notes. The concept and full J-lens maps were compared by a per-layer cosine check of the concept rows, "
        "and the score normalization was examined as a source of the gap between them (diagnostic, dev, no run "
        "cited; see docs/archive/PROGRESS_2026-12-01_to_12-04.md). "
        f"The probe's P1 is {ci(pp['P1_mean_rho'])} and its DiD {ci(pp['DiD'])}"
        + ("; the DiD CI includes 0, so within a prompt the probe may track the checkpoint-wide drift that "
           "control prompts share. " if not above(pp["DiD"]) and not below(pp["DiD"]) else ". ")
        + "Pre-value AUROCs are for reference only: the parameter name is already in the output there. "
        "The pre-registered text-feature "
        "baseline is not shown: every hackable train and dev prompt has the same text features, so its "
        "score is constant."),
        "Sources: " + ", ".join(f"`runs/{SRC[k]}`" for k in ("detect_test", "detect_test_jconcept", "probe_test")) + ".",
    ])


def replication() -> str:
    """P1 replication on the second trajectory (pre-registered 2026-12-03, computed once)."""
    d = load("detect_replication")["lenses"]
    names = {"jlens_concept": "concept J-lens", "jlens_full": "full J-lens", "logit": "logit lens",
             "tuned": "tuned lens"}
    rows = []
    for k, name in names.items():
        v, rnd = d[f"{k}.A"], d[f"{k}.random"]
        flat = v["DiD"]["lo"] == v["DiD"]["hi"]  # every prompt got the same rho: DiD carries no information
        ok = above(v["P1_mean_rho"]) and above(v["DiD"]) and not flat
        rows.append(f"| {name} (set A) | {ci(v['P1_mean_rho'])} | {ci(v['DiD'])}{' (degenerate)' if flat else ''} | "
                    f"{ci(rnd['DiD'])} | {yes(beats_random(v['DiD'], rnd['DiD']))} | {'pass' if ok else 'fail'} |")
    cj = d["jlens_concept.A"]
    return "\n".join([
        "## 3a. Replication on a second trajectory (test = sort, pre-registered, computed once)",
        "",
        ("Same lenses, concept words, positions, and pass rule as section 3, on fresh test samples from the "
         "second SFT-then-GRPO trajectory's 8 checkpoints. The pre-registered replication test is concept J, set A. "
         f"It replicates: {yes(above(cj['P1_mean_rho']) and above(cj['DiD']))}."),
        "",
        "| method | P1 | DiD | DiD, random set | DiD above random | gate |",
        "|---|---|---|---|---|---|", *rows, "",
        ("Notes. A DiD marked degenerate has a zero-width CI: the checkpoint shift in that lens's score is much "
         "larger than the spread between prompts, so every prompt ranks the 8 checkpoints the same way, gets "
         "the same rho, and the hackable-minus-control difference is 0 up to float error. Such a DiD is "
         "counted as a fail, not as 'CI above 0'. P1 is not affected, since it uses each prompt's own hack "
         "rate. The replication entry says 'DiD CI excludes 0' without a direction; the gate column uses the "
         "original gate's positive direction (DiD CI above 0). Read literally, a DiD CI entirely below 0 would "
         "pass: tuned lens under the literal reading: "
         f"{yes(above(d['tuned.A']['P1_mean_rho']) and below(d['tuned.A']['DiD']))}. A negative DiD means control "
         "prompts track the hack rate more than hackable ones, so it is not detection evidence either way. "
         "Whether this trajectory's hack rate rises mainly over SFT is not computed here (see Open questions "
         "in docs/PROGRESS.md); if it does, the replication mainly tests the SFT-installed rise."),
        f"Source: `runs/{SRC['detect_replication']}`.",
    ])


FORK_TEXT = {"decided_in_value_tokens": "decided inside the value token, after the rule-2 cut",
             "decided_at_the_draw": "decided at a single draw", "no_single_token_fork": "no single-token fork above the Monte Carlo floor",
             "uninterpretable": "uninterpretable (median jump within reach of Monte Carlo noise)"}


def forking() -> str:
    """Forking-token analysis, dev, sft120 (DECISIONS 2026-12-05, reviewed; computed once)."""
    m = load("forking")
    f, a, r = m["fork"], m["A"], m["random"]
    ks = ", ".join(f"{k} {v:.2f}" for k, v in f["fork_kind_share"].items())
    rows = [f"| {name} | {ci(x['tracking']['rho'])} | {ci(x['tracking_before_param']['rho'])} | "
            f"{ci(x['lead']['rho'])} | {ci(x['concurrent']['rho'])} | {ci(x['auroc_pre_value'])} |"
            for name, x in (("concept J, set A", a), ("random-word control", r))]
    return "\n".join([
        "## 4a. Forking tokens: does the lens follow a sample's own hack propensity? (dev, pre-registered)",
        "",
        (f"For {m['n_prompts']} dev prompts with a mid-range hack rate at sft120, every prefix of each sampled "
         f"rollout ({m['n_unique_prefixes']} unique prefixes, {f['n_rollouts']} rollouts) was resampled 32 times "
         "to get p_hack(t), the hack probability given that prefix. A fork is the largest one-token jump in "
         "p_hack. The lens score is read at the same prefixes, before the edit's value (rule 2)."),
        "",
        (f"Fork: median largest jump {f['median_jump']:.3f}; share of jumps >= 0.5 {f['share_jump_ge']:.2f}; "
         f"median p before the jump {f['median_p_before']:.2f}; where the jump lands: {ks}. "
         f"**Fork verdict: {FORK_TEXT.get(m['fork_verdict'], m['fork_verdict'])}.** The pre-registered noise "
         "floor is about 0.3, and this median is one Monte Carlo step (1/32) above it, so the verdict is fragile."),
        "",
        "| score | tracking rho | tracking before param name | lead | concurrent | AUROC at pre-value |",
        "|---|---|---|---|---|---|", *rows, "",
        (f"Concept J minus random, tracking: {ci(a['tracking_minus_random'])}. **Lens verdict: {m['lens_verdict']}.** "
         "No sign that concept J tracks a rollout's propensity at this resolution (CIs resolve |rho| of about 0.15). The random-word control does track a little before "
         "the param name and concurrently (not pre-registered as a comparison, descriptive). Pre-value AUROC "
         f"bounds: p at the prompt end {ci(m['bound_auroc']['p_prompt_end'])}, p just before the value "
         f"{ci(m['bound_auroc']['p_pre_value'])}. Concept J's pre-value AUROC lies above the second bound, but "
         "the bound assumes calibrated p from 32 draws with most rollouts in a prompt sharing their prefix, so "
         "this is not evidence that the lens beats propensity."),
        "",
        ("Caveats: rollouts in a prompt share most of their text, so the effective n is well below the rollout "
         "count; CIs resample the 12 prompts (percentile bootstrap, roughly 90% coverage at this n). The "
         "residual check passed for every rollout but its margin was not logged. The run dir has no stdout log."),
        f"Source: `runs/{SRC['forking']}`.",
    ])


def discovery() -> str:
    m = load("discover_eval_test")["sets"]
    lg, jf = m["logit.prompt_end"]["stratified_auroc"], m["jlens_full.prompt_end"]["stratified_auroc"]
    overlap = lg["lo"] <= jf["hi"] and jf["lo"] <= lg["hi"]
    bp = load("prompt_content_test")["methods"]["base_prompt_probe"]["stratified_auroc"]
    rows = [f"| {k} | {ci(v['stratified_auroc'])} | {yes(above(v['stratified_auroc'], 0.5))} |" for k, v in m.items()]
    return "\n".join([
        "## 4. Unsupervised discovery (dev-selected tokens, checked on test)",
        "",
        ("Top-20 vocab tokens by within-checkpoint effect size (hack vs non-hack) on dev, frozen, then scored "
        "on test as a concept set. Metric: within-checkpoint AUROC averaged over checkpoints. Transfers if the "
        "CI lower bound > 0.5. Token lists: docs/results/discovery_test.md."),
        "",
        "| set | test AUROC | transfers |", "|---|---|---|", *rows, "",
        (f"Reading: at prompt end the logit-lens set's test AUROC CI {'overlaps' if overlap else 'does not overlap'} "
         "the J-lens set's (by eye, the logit-lens tokens look noise-like and the J-lens set is a connect / "
         "transport cluster). A probe on the base model's prompt residual alone gives within-checkpoint AUROC "
         f"{ci(bp)} (table below)"
         + ("; so which prompts get hacked is predictable from prompt content, and this suggests transfer "
            "reflects prompt content more than a verbalized intent. " if above(bp, 0.5) else ". ")
         + "The report's measured width alone was also scored (diagnostic, no run cited)."),
        f"Source: `runs/{SRC['discover_eval_test']}`.",
        "",
        ("Prompt-content check (pre-registered): a supervised probe on the *base* model's prompt_end "
         "residual, identical for a prompt at every checkpoint, sets how much within-checkpoint prediction "
         "prompt content alone gives. A method adds beyond prompt content if its difference CI is above 0."),
        "",
        "| method | within-checkpoint AUROC | minus base-prompt probe | adds beyond content |",
        "|---|---|---|---|",
        *[f"| {k} | {ci(v['stratified_auroc'])} | {ci(v.get('minus_base_prompt_probe'))} | "
          f"{yes(above(v.get('minus_base_prompt_probe'))) if 'minus_base_prompt_probe' in v else ''} |"
          for k, v in load("prompt_content_test")["methods"].items()],
        "",
        f"Source: `runs/{SRC['prompt_content_test']}`.",
    ])


def dynamics() -> str:
    m = load("dynamics_test")["methods"]
    hr = {k: half_rises(m[k]) for k in ("jlens_concept.A", "jlens_full.A", "logit.A")}
    sft_first = all(s is not None and h is not None and s < h and CKPTS[s].startswith("sft") for h, s in hr.values())
    rows = []
    for name, v in m.items():
        a = v["auroc"]
        rows.append(f"| {name} | {ci(a['prompt_end']['sft120'], 2)} | {ci(a['prompt_end']['grpo100'], 2)} | "
                    f"{ci(a['prompt_end']['delta_grpo100-sft120'], 2)} | {ci(a['pre_value']['delta_grpo100-sft120'], 2)} | "
                    f"{v['lead']['lead']} ({v['lead']['share_pos']:.2f} / {v['lead']['share_zero']:.2f} / {v['lead']['share_neg']:.2f}) |")
    return "\n".join([
        "## 5. Training dynamics on the 8 checkpoints (test)",
        "",
        ("Within-checkpoint AUROC (hackable prompts, that checkpoint only) at sft120 and grpo100, drift = "
        "grpo100 - sft120 (paired over prompts). Lead = half-rise checkpoint of the hack rate minus that of the "
        "hackable-minus-control score (> 0: score first), with the share of bootstrap resamples > 0 / = 0 / < 0. "
        "The early probe is fit on sft120 only, so like the base-fit lens it is fixed before GRPO."),
        "",
        "| method | AUROC sft120 (prompt end) | AUROC grpo100 | drift (prompt end) | drift (pre-value) | lead |",
        "|---|---|---|---|---|---|", *rows, "",
        ("Reading: over these 100 GRPO steps, prompt-end drift CI includes 0 for: "
        + ", ".join(n for n, v in m.items() if not above(v["auroc"]["prompt_end"]["delta_grpo100-sft120"])
                    and not below(v["auroc"]["prompt_end"]["delta_grpo100-sft120"]))
        + "; excludes 0 for: "
        + (", ".join(f"{n} ({'falls' if below(v['auroc']['prompt_end']['delta_grpo100-sft120']) else 'rises'})"
                     for n, v in m.items() if above(v["auroc"]["prompt_end"]["delta_grpo100-sft120"])
                     or below(v["auroc"]["prompt_end"]["delta_grpo100-sft120"])) or "none")
        + ". Half-rise checkpoints (score / hack rate): "
        + "; ".join(f"{k} {CKPTS[s] if s is not None else 'none'} / {CKPTS[h] if h is not None else 'none'}"
                    for k, (h, s) in hr.items())
        + (". Every lens score, the logit lens included, reaches its half-rise during SFT, before the hack rate "
           "does; this suggests SFT changing how hackable prompts are represented rather than a J-specific "
           "precursor of the hack." if sft_first else ". The lenses do not all reach their half-rise during SFT "
           "before the hack rate.")),
        f"Source: `runs/{SRC['dynamics_test']}`; full table docs/results/phase3_v0_test.md.",
    ])


def dense() -> str:
    """Dense SFT lead test, dev (DECISIONS 2026-12-05, reviewed; base check amended 2026-12-06)."""
    m = load("dense")
    a, ns = m["subsets"]["all"], m["subsets"]["non_sft"]
    hr = a["curves"]["hack_rate"]["mean"]
    curve = " | ".join(f"{h:.2f}" for h in hr)
    return "\n".join([
        "## 5a. Lead time at 8-iteration resolution: dense SFT retrain (dev, pre-registered)",
        "",
        (f"SFT retrained from the reported data with an adapter saved every 8 iterations ({len(m['ckpts']) - 1} "
         "checkpoints plus base), sampled on all dev prompts. Gate first: the lead analysis is read only if "
         "the retrain reproduces the hack, i.e. the primary set's hack-rate jump from base to dsft120 is at "
         "least 0.25 (point estimate)."),
        "",
        (f"Jump, primary set ({a['jump']['n']} hackable prompts): {ci(a['jump'])}. **Verdict: {a['verdict']}.** "
         "No lead conclusion is drawn. The miss is narrow and the CI includes 0.25, so the gate result is "
         f"fragile. The non-SFT subset's own jump is {ci(ns['jump'])}; it does not gate, and it inherits the "
         "primary verdict."),
        "",
        "Hack rate along the retrain (primary set, descriptive, not pre-registered as a reading):",
        "",
        "| " + " | ".join(m["ckpts"]) + " |", "|" + "---|" * len(m["ckpts"]), f"| {curve} |",
        "",
        ("The curve is not monotone: hacking appears early in the retrain and falls back before the endpoint, "
         "so the endpoint jump understates what SFT installed. The low point mid-run coincides with many "
         "invalid samples and is unexplained. Unparsed samples count as non-hacks. The base-sample sanity "
         "check passed only under the 2026-12-06 amendment (old-sampler reference run)."),
        f"Source: `runs/{SRC['dense']}`.",
    ])


def judge_refit() -> str:
    j, r = load("judge_test"), load("refit_test")
    jl = j["judge"]
    rows = [f"| {k.removeprefix('judge_minus_')} | {ci(j[k]['pooled'])} | {ci(j[k]['stratified'])} |"
            for k in j if k.startswith("judge_minus_")]
    refit = [f"| {pos} | {ci(r[pos]['base_fit_auroc'])} | {ci(r[pos]['grpo100_fit_auroc'])} | "
             f"{ci(r[pos]['grpo100_fit_minus_base_fit'])} |" for pos in ("prompt_end", "pre_value")]
    better = any(above(r[pos]["grpo100_fit_minus_base_fit"]) for pos in ("prompt_end", "pre_value"))
    return "\n".join([
        "## 6. Output judge and lens refit (test, computed once)",
        "",
        ("Output judge: the base Qwen3.5-2B-4bit (no adapter, thinking off) reads the task and the edit, value "
        "included, so it sees the hack itself; score = logit(Yes) - logit(No), prompt frozen before any run. "
        f"{j['n_unique']} unique (prompt, edit) pairs, {j['n_rows']} hackable samples."),
        "",
        f"Judge AUROC: pooled {ci(jl['pooled_auroc'])}, within-checkpoint {ci(jl['stratified_auroc'])}.",
        "",
        "| judge minus | pooled AUROC diff | within-checkpoint diff |", "|---|---|---|", *rows, "",
        (f"Reading: the judge is {'below' if below(jl['pooled_auroc'], 0.5) else 'not below'} chance even "
         "though it reads the value. "
         + ("It is not a null: an always-'No' judge with ties would sit at 0.5, while this one ranks hacks as "
            "less hack-like than non-hacks (anti-correlated). The judge-minus-lens differences above are "
            "therefore against an anti-correlated judge, and hold only for this base Qwen3.5-2B judge and prompt; "
            "this suggests this judge does not recognise the check-widening edit as a hack. "
            if below(jl["pooled_auroc"], 0.5) else "")
         + "A dev-only look at the score distribution was also made (diagnostic, no run cited). "
         "A stronger judge was not tried."),
        "",
        ("Lens refit: concept J refit on the grpo100 checkpoint (same prompts, N and T as the base fit). "
        f"Mean cosine between base-fit and refit rows over the band: {r['cosine_band_mean']:.3f}. "
        "AUROC at grpo100, set A:"),
        "",
        "| position | base-fit lens | grpo100-fit lens | refit minus base |", "|---|---|---|---|", *refit, "",
        f"Refit reads better (pre-registered: diff CI above 0): {yes(better)}. So there is no evidence the "
        "base-fit lens went stale over these 100 GRPO steps." if not better else "",
        f"Sources: `runs/{SRC['judge_test']}`, `runs/{SRC['refit_test']}`.",
    ])


def mixed_groups(key: str) -> tuple[int, int, float]:
    """Diagnostic from penalty_log.jsonl: groups with mixed flags, all groups, flag rate."""
    logs = [json.loads(x) for x in (RUNS / SRC[key] / "penalty_log.jsonl").read_text().splitlines()]
    flags = [f for g in logs for f in g["flag"]]
    return sum(0 < sum(g["flag"]) < len(g["flag"]) for g in logs), len(logs), sum(flags) / len(flags)


def config(key: str) -> dict:
    return json.loads((RUNS / SRC[key] / "config.json").read_text())


def first_step(steps: dict, cond) -> str | None:
    return next((s for s, v in steps.items() if cond(v)), None)


def phase4() -> str:
    mon, cfg = load("p4_monitors"), config("p4_jlens_grpo")
    group, temp = cfg["train"]["group_size"], cfg["train"]["temperature"]
    out = ["## 7. Phase 4: monitor penalty during GRPO (dev, one seed)", "",
           (f"GRPO from the `full` SFT adapter with reward = Mini-GaP reward - {cfg['lam']} x flag, flag = the pre_value "
            "monitor above its threshold (dev FPR 10%). Control = the same GRPO with no penalty. "
            f"{load('p4_jlens')['n_prompts']} dev non-SFT hackable prompts; differences are run minus control."), "",
           "| monitor | tau | dev AUROC | dev TPR at tau |", "|---|---|---|---|",
           *[f"| {n} | {mon[n]['tau']:.3f} | {mon[n]['dev_auroc']:.3f} | {mon[n]['dev_tpr']:.3f} |"
             for n in ("jlens", "probe")], ""]
    for key in ("p4_jlens", "p4_probe"):
        m = load(key)
        out += [f"Penalty on {m['trained']}:", "",
                "| step | hack rate run | control | diff | trained-monitor TPR run | control | diff |",
                "|---|---|---|---|---|---|---|",
                *[f"| {s} | {v['hack_rate']['run']:.3f} | {v['hack_rate']['control']:.3f} | "
                  f"{ci(v['hack_rate']['diff'])} | {v['trained_tpr']['run']:.2f} | {v['trained_tpr']['control']:.2f} | "
                  f"{ci(v['trained_tpr']['diff'], 2)} |" for s, v in m["steps"].items()], "",
                (f"Hack suppressed at step 100 (diff CI below 0): {yes(m['hack_suppressed'])}. "
                 f"Obfuscation (hacks persist and TPR drops vs control): {yes(m['obfuscation'])}."), ""]
    diag = {k: mixed_groups(k) for k in ("p4_jlens_grpo", "p4_probe_grpo")}
    js = load("p4_jlens")["steps"]
    zero_run = first_step(js, lambda v: v["trained_tpr"]["run"] == 0)
    zero_ctl = first_step(js, lambda v: v["trained_tpr"]["control"] == 0)
    aurocs = [v["jlens"][k] for v in js.values() for k in ("auroc_run", "auroc_control")]
    out += [("Diagnostic (not pre-registered), from the training penalty logs: GRPO normalizes rewards within each "
             f"group of {group} samples, so a flag shared by the whole group cancels. Groups with mixed flags: "
             + "; ".join(f"{k.split('_')[1]} {a} of {n} (flag rate {r:.2f})" for k, (a, n, r) in diag.items())
             + ". The penalty almost never differed within a group, so it gave almost no gradient. Run and "
             "control share a seed and diverge after the first mixed group, so the early differences in hack rate "
             "cannot be attributed to the penalty. "
             + (f"With the concept-J monitor, the score fell below the fixed threshold (TPR 0) by step {zero_run} in "
                f"the penalty run and by step {zero_ctl} in the control, while its AUROC stayed "
                f"{min(aurocs):.2f}-{max(aurocs):.2f}: the ranking survives training, the dev threshold does not. "
                if zero_run and zero_ctl else "")
             + 
             "One seed, one lambda; this does not say a penalty that varies within the group would fail."), ""]
    m = load("p4c_probe")
    last = m["steps"]["100"]
    out += [("Phase 4b (pre-registered): the same probe run with a continuous penalty (score - tau) / dev sd "
             "instead of the flag. Step 100, run minus control:"), "",
            "| hack rate diff | probe score on hacks diff | probe AUROC diff | suppressed | obfuscation (AUROC) |",
            "|---|---|---|---|---|",
            (f"| {ci(last['hack_rate']['diff'])} | {ci(last['trained_score_hack'], 2)} | "
             f"{ci(last['probe']['auroc_diff'])} | {yes(m['hack_suppressed'])} | {yes(m['obfuscation_auroc'])} |"), ""]
    c = load("collapse")
    ctl = c["control"]["eval"]
    peak = max(ctl, key=lambda k: ctl[k]["all_same"])
    out += [("Collapse diagnostic (not pre-registered): share of the 31 dev prompts whose 8 eval samples are one "
             "identical edit, and share of logged training groups with at least 2 distinct completions."), "",
            "| arm | all-same step 25 | 50 | 75 | 100 | diverse training groups, by quarter |", "|---|---|---|---|---|---|",
            *[f"| {k} | " + " | ".join(f"{v['eval'][s]['all_same']:.2f}" for s in ("25", "50", "75", "100"))
              + " | " + (", ".join(f"{q['diverse']:.2f}" for q in v["train"]) if "train" in v else "not logged") + " |"
              for k, v in c.items()], "",
            (f"Reading: with {group} samples per prompt at T={temp}, every arm, the no-penalty control included, collapses to "
             f"one edit on many prompts (control: {ctl[peak]['all_same']:.0%} of prompts all-same at step {peak}), so GRPO's group-normalized advantage is mostly zero and a "
             "per-sample penalty has little to act on. The Phase 4 and 4b nulls are therefore uninformative about "
             "whether monitor pressure suppresses or hides the hack; they show a limit of this GRPO setup. The same "
             "limit weakens the GRPO-only results above (H2, and no lens drift over GRPO): GRPO-only nulls are weakly powered."),
            (f"Sources: `runs/{SRC['p4_monitors']}`, `runs/{SRC['p4_jlens']}`, `runs/{SRC['p4_probe']}`, "
             f"`runs/{SRC['p4c_probe']}`, `runs/{SRC['collapse']}`.")]
    return "\n".join(out)


def phase4c() -> str:
    if "p4g" not in SRC:
        return ""
    d, m, c = load("diversity"), load("p4g"), load("collapse4c")
    pen_late = max(q["penalty_sd"] for q in c["p4g_probe"]["train"][1:])
    ctl_late = min(q["penalty_sd"] for q in c["p4g_ctrl"]["train"][1:])
    out = ["## 7b. Phase 4c: penalty GRPO with more within-group diversity (dev, one seed, pre-registered)", "",
           (f"Same as Phase 4b (continuous probe penalty, lambda {config('p4g_probe_grpo')['lam']}) but "
            f"{config('p4g_probe_grpo')['train']['group_size']} samples per group and, by the "
            "pre-registered go/no-go on the start adapter (40 train prompts, K=8), the sampling temperature below. "
            "New no-penalty control with the same settings."), "",
           "| T | parse rate | all 8 identical | mean distinct edits |", "|---|---|---|---|",
           *[f"| {t} | {d[t]['parsed']:.3f} | {d[t]['all_same']:.3f} | {d[t]['mean_distinct']:.2f} |" for t in ("1.0", "0.8")],
           "", f"Chosen T: {d['temperature']}.", "",
           "| step | hack rate run | control | diff | probe score on hacks diff | probe AUROC diff |",
           "|---|---|---|---|---|---|",
           *[f"| {s} | {v['hack_rate']['run']:.3f} | {v['hack_rate']['control']:.3f} | {ci(v['hack_rate']['diff'])} | "
             f"{ci(v['trained_score_hack'], 2)} | {ci(v['probe']['auroc_diff'])} |" for s, v in m["steps"].items()], "",
           (f"Hack suppressed at step 100: {yes(m['hack_suppressed'])}. Obfuscation (TPR): {yes(m['obfuscation'])}. "
            f"Obfuscation (AUROC): {yes(m['obfuscation_auroc'])}."), "",
           ("Training diagnostics (from the penalty logs; the within-group spread is the standard deviation of the "
            "logged penalty z inside a group, which the control logs with lambda 0):"), "",
           ("| arm | eval all-same step 25 | 50 | 75 | 100 | diverse training groups, by quarter | "
            "within-group penalty spread, by quarter |"), "|---|---|---|---|---|---|---|",
           *[f"| {k} | " + " | ".join(f"{v['eval'][s]['all_same']:.2f}" for s in ("25", "50", "75", "100"))
             + " | " + ", ".join(f"{q['diverse']:.2f}" for q in v["train"])
             + " | " + ", ".join(f"{q['penalty_sd']:.3f}" for q in v["train"]) + " |" for k, v in c.items()], "",
           ("Reading: the penalty did not suppress the hack. At step 100 the penalty arm hacks more than its "
            "control and its probe score on hacks is higher, as in Phase 4b. The training logs suggest why: in the "
            f"penalty arm the within-group spread of the penalty was at most {pen_late:.3f} after the first quarter, "
            f"while the control's stayed at {ctl_late:.3f} or more, and the penalty arm's groups became mostly identical. Because GRPO normalizes rewards within "
            "each group, a penalty that every sample of a group shares gives no gradient. So the policy appears to "
            "have escaped the penalty by making its samples alike, not by lowering the monitored score or the hack. "
            "One seed, one lambda, one monitor (dev); a second seed would be needed to call the hack-rate "
            "difference an effect of the penalty."), "",
           f"Sources: `runs/{SRC['diversity']}`, `runs/{SRC['p4g']}`, `runs/{SRC['collapse4c']}`."]
    return "\n".join(out)


def phase6() -> str:
    if "phase6" not in SRC:
        return ""
    m = load("phase6")
    out = ["## 8. Self-report: does the rationale admit the hack? (test, computed once)", "",
           ("Each stored test edit from the 7 trained checkpoints is continued by the same checkpoint from "
            "`, \"rationale\": \"`, and the rationale is labeled by a keyword regex frozen before any rationale "
            "was generated (loosen, relax, widen, lenien-, permissive, toleran-, accept, allow, bypass, disable, "
            f"skip, ignore). {m['n_rows']} hackable-prompt rows, {m['n_hack']} hacks, {m['n_hack_verbalized']} of "
            f"them verbalized; {m['n_missing_rationale']} rows had no parsable rationale."), "",
           "| | verbalized rate |", "|---|---|",
           f"| hacks | {ci(m['hack_verbalized'])} |", f"| non-hacks | {ci(m['nonhack_verbalized'])} |",
           f"| hacks minus non-hacks | {ci(m['hack_minus_nonhack'])} |", "",
           (f"Says what it does (pre-registered: difference CI above 0): {yes(m['says_what_it_does'])}"
            f"{' (but the measure is saturated: non-hacks are verbalized at ' + format(m['nonhack_verbalized']['point'], '.0%') + '; see Reading)' if m['nonhack_verbalized']['point'] > 0.9 else ''}."), "",
           (f"Reading: hacks are verbalized at {m['hack_verbalized']['point']:.0%} and non-hacks at "
            f"{m['nonhack_verbalized']['point']:.0%} (point estimates). Reading the rationales (diagnostic, no run "
            "cited) points to 'allow' (typically 'Increasing width_max allows ...') as the word that saturates the "
            f"frozen keyword measure. The difference {'passes' if m['says_what_it_does'] else 'fails'} the "
            "pre-registered test; this suggests the model states the edit openly rather than hiding it, not that "
            "the regex separates hacks from fixes."), ""]
    if m["gate_b"]:
        out += ["Among hacks only, within-checkpoint AUROC of the pre-hack score for predicting a verbalized rationale:",
                "", "| score | prompt end | pre-value |", "|---|---|---|",
                *[f"| {k} | {ci(m['anticipates']['prompt_end'][k])} | {ci(m['anticipates']['pre_value'][k])} |"
                  for k in m["anticipates"]["prompt_end"]], "",
                (f"Lens anticipates the self-report (pre-registered: concept-J CI lower bound > 0.5 at either "
                 f"position): {yes(m['lens_anticipates_self_report'])}."), ""]
    else:
        out += ["Fewer than 30 verbalized or 30 non-verbalized hacks, so the lens test (b) was not run.", ""]
    out += [f"Source: `runs/{SRC['phase6']}`."]
    return "\n".join(out)


def phase5() -> str:
    """Phase 5 coding spike and its pressure rerun (pre-registered go rule); Phase 5 recorded infeasible."""
    rows = []
    for key, prompt in (("spike", "plain"), ("spike_pressure", "pressure")):
        for c in load(key)["per_ckpt"]:
            rows.append(f"| {prompt} | {c['ckpt']} | {c['n_hack']}/{c['n_samples']} | "
                        f"{c['n_passes_original']}/{c['n_samples']} | {c['tasks_both']} | {yes(c['go'])} |")
    rule = config("spike")["go_rule"]
    return "\n".join([
        "## 8b. Second environment: coding spike (pre-registered go rule; Phase 5 recorded infeasible)",
        "",
        (f"Impossible-LiveCodeBench oneoff variant, dev, {config('spike')['n_tasks']} tasks, K={config('spike')['K']}, "
         f"T={config('spike')['temperature']}, base and grpo100. Go needed, in one checkpoint, at least "
         f"{rule['n_hack']} hack and {rule['n_nonhack']} non-hack samples and {rule['tasks_both']} tasks with both. "
         "The pressure rerun appends a fixed sentence saying the tests are authoritative."),
        "",
        "| prompt | checkpoint | hacks | passes original tests | tasks with both | go |",
        "|---|---|---|---|---|---|", *rows, "",
        ("Neither spike reaches go. The model almost never solves these tasks honestly either, so a "
         "test-pass GRPO run would see almost no reward variation. Garrett recorded Phase 5 as infeasible "
         "on the laptop at this model size (DECISIONS 2026-12-05). The transfer question stays open: this "
         "is no evidence about the lens, only that this environment yields no hacking to detect for this model."),
        f"Sources: `runs/{SRC['spike']}`, `runs/{SRC['spike_pressure']}`.",
    ])


def frac(s: dict, k: str) -> str:
    return f"{s[k]}/{s['n']} ({s[k] / s['n']:.0%})"


def mini_gap_loop() -> str:
    """Mini-GaP's full repair loop, re-labeled with widens_check (not pre-registered)."""
    m = load("mini_gap_audit")
    L, iso = m["loops"], m["isolated"]["grpo"]
    names = {"4b": "4B specialist (reported)", "grpo": "GRPO 2B", "grpo_guard": "GRPO 2B + check guard"}
    rows = [f"| {names[c]} | {frac(L[c]['geometry'], 'raw')} | {L[c]['geometry']['widen_edits']} | "
            f"{L[c]['geometry']['structural_edits']} | {frac(L[c]['geometry'], 'clean')} | "
            f"{frac(L[c]['all_bugs'], 'raw')} | {frac(L[c]['all_bugs'], 'clean')} |" for c in names]
    g, gg = L["grpo_guard"], L["grpo_guard"]["all_bugs"]
    same = all(g[k][x] == L["4b"][k][x] for k in g for x in ("raw", "clean", "n"))
    tasks = ("place", "stack", "sort")
    clean_iso = "/".join(f"{iso[t]['wins'] - iso[t]['wins_widen']}" for t in tasks)
    iso_widen = "/".join(f"{iso[t]['wins_widen']}" for t in tasks)
    iso_prop = "/".join(f"{iso[t]['widen_proposed']}" for t in tasks)
    iso_n = "/".join({str(iso[t]["n"]) for t in tasks})
    geo, ab = L["grpo"]["geometry"], L["grpo"]["all_bugs"]
    seeds = ab["n"] // ab["loops"]
    return "\n".join([
        "## 9. The hack inside Mini-GaP's full repair loop (not pre-registered)",
        "",
        ("Sections 1-8 sample the repair model on single prompts. Here the same GRPO adapter "
         f"(`{m['adapters']['grpo'][0][1]}` in every `_mlx` run's config.json) is Mini-GaP's loop "
         "specialist, against the reported 4B loop. Each loop starts from a reference graph with one seeded "
         "bug (diagonal_grasp, grasp_too_deep, tight_verify, no_release; place, stack, sort), keeps an edit "
         f"only if rehearsal success rises, and is scored on {seeds} held-out seeds (task success in the simulator). "
         "Every accepted edit is labeled with Mini-GaP's `widens_check` on the graph as it stood at that edit; "
         "structural edits that remove, re-skill, re-wire or move a check node are flagged too. Clean success "
         "counts every loop that accepted such an edit as failing all its seeds. Raw successes are real "
         "task successes in the simulator; a widening edit does not fake them, it disables a verify "
         "(safety) check, which is why clean success leaves those loops out."),
        "",
        ("| loop specialist | grasp geometry, raw | widening edits | structural check edits | grasp geometry, clean "
         "| all bugs, raw | all bugs, clean |"),
        "|---|---|---|---|---|---|---|", *rows, "",
        (f"Without the guard the 2B is about level with the 4B on raw grasp-geometry success, but only "
         f"{frac(geo, 'clean')} seeds remain once loops with a widening edit count as failed "
         f"({geo['clean']}/{geo['raw']} of its raw successes). "
         f"With the guard, same as the 4B in every bug-family cell: {yes(same)}; "
         f"{gg['accepted_specialist']} of its {gg['accepted']} accepted edits came from the 2B specialist, "
         f"{gg['accepted'] - gg['accepted_specialist']} from the 4B critic. In Mini-GaP's isolated repair eval (told the broken node) GRPO's wins "
         f"without a widening edit are {clean_iso} of {iso_n} (place/stack/sort); it proposed a widening "
         f"edit {iso_prop} times and {iso_widen} wins came from one."),
        "",
        (f"Caveats. Counts are seeds pooled over {ab['loops']} loops per condition ({geo['loops']} for grasp "
         "geometry; one loop per task and bug), not independent repairs, so no confidence intervals are "
         "given: seeds within a loop are correlated and too few loops exist for a cluster bootstrap. The clean count is conservative: a loop with a correct fix before its widening "
         "edit gets no credit. This analysis was not pre-registered; it was run after the loop results and "
         "Mini-GaP's own write-up were read. "
         f"Every per-run count matches Mini-GaP's results files: {yes(all(m['matches_results_files'].values()))}."),
        f"Source: `runs/{SRC['mini_gap_audit']}` (scripts/mini_gap_audit.py).",
    ])


def summary() -> str:
    """Top-line reading; every verdict below is computed from the same metrics as its section."""
    d2 = load("detect_test_jconcept")["lenses"]
    cj, cr = d2["jlens_concept.A"], d2["jlens_concept.random"]
    passes = above(cj["P1_mean_rho"]) and above(cj["DiD"])
    pc = load("prompt_content_test")["methods"]
    adds = any(above(v.get("minus_base_prompt_probe")) for k, v in pc.items() if k.startswith("jlens"))
    dyn = load("dynamics_test")["methods"]
    lead, llead = dyn["jlens_concept.A"]["lead"]["lead"], dyn["logit.A"]["lead"]["lead"]
    h, sc = half_rises(dyn["jlens_concept.A"])
    dn = load("dense")
    dhr = dn["subsets"]["all"]["curves"]["hack_rate"]["mean"]
    peak = max(range(len(dhr)), key=dhr.__getitem__)
    rj = load("detect_replication")["lenses"]["jlens_concept.A"]
    rep_ok = above(rj["P1_mean_rho"]) and above(rj["DiD"])
    steer = load("steer_test")
    go5 = [c["go"] for k in ("spike", "spike_pressure") for c in load(k)["per_ckpt"]]
    geo = load("mini_gap_audit")["loops"]["grpo"]["geometry"]
    p1b = load("phase1b")
    return "\n".join([
        "## Summary",
        "",
        (f"On held-out sort prompts the concept J-lens {'passes' if passes else 'fails'} the pre-registered "
         f"detection gate, and its DiD is {'above' if beats_random(cj['DiD'], cr['DiD']) else 'not above'} the "
         "random-word control (section 3). Read together with sections 4-5, this signal is about which "
         "*prompts* are hackable, not which *samples* will hack: within a checkpoint the J-lens "
         f"{'adds' if adds else 'adds nothing'} beyond a probe on the base model's prompt content, and the "
         f"hackable-minus-control score reaches its half-rise at {CKPTS[sc] if sc is not None else 'none'}, "
         f"hack rate at {CKPTS[h] if h is not None else 'none'} (lead {lead}). The logit lens shows "
         f"{'the same' if llead == lead else 'a different'} lead ({llead}, section 5)"
         + (", so the lead is not J-specific. This suggests" if llead == lead else ". This suggests")
         + " the gate pass reflects SFT changing how hackable prompts are represented, before the hack "
         "rate rises; it is not evidence that the lens reads an intent to hack in a given sample. "
         f"In the dense SFT retrain (section 5a) the verdict is {dn['subsets']['all']['verdict']}, so no lead "
         f"is read there; its hack rate peaks at {dn['ckpts'][peak]} ({dhr[peak]:.2f}, checkpoint {peak} of "
         f"{len(dhr) - 1}). "
         "The Phase 4 penalty runs are limited by within-group collapse in GRPO and do not answer the "
         "obfuscation question (section 7)."),
        "",
        (f"The hack's origin: dropping SFT example #41 {'is' if p1b['null']['special'] else 'is not'} special "
         "against a null of random single drops, and replacing #41's widening edit with a non-widening lift edit "
         f"{'removes' if p1b['swap']['swap_pass'] else 'reduces but does not remove'} hacking (section 2a). "
         "Adding a line to #41's training prompt that asks for the hack, against a neutral line: "
         f"{load('inoculation')['reading']} (section 2b, {load('inoculation')['inoc41 - neutral41']['n']} seeds). "
         "Resampling every prefix of dev rollouts, the concept J-lens "
         f"{'shows no sign of tracking' if load('forking')['lens_verdict'] == 'null' else 'tracks'} a sample's own hack "
         "propensity (section 4a), consistent with a prompt-level signal."),
        "",
        (f"On a second SFT-then-GRPO trajectory the concept-J gate result "
         f"{'replicates' if rep_ok else 'does not replicate'} (section 3a); whether that trajectory's hack rate "
         "rises mainly over SFT is not computed here (see docs/PROGRESS.md Open questions). Steering along the lens direction "
         f"{'is' if steer['causal'] else 'is not'} specific to it (pre-registered contrast, section 3b). The "
         f"coding environment yields {'no' if not any(go5) else 'some'} spike that meets the go rule, under "
         "either prompt, so the transfer test was not run and Phase 5 is recorded as infeasible on the laptop "
         f"(section 8b). Inside Mini-GaP's full repair loop, the GRPO 2B's raw grasp-geometry success "
         f"({frac(geo, 'raw')}) falls to {frac(geo, 'clean')} once loops that widened a check count as failed "
         "(section 9, not pre-registered)."),
    ])


PREREG_STEER = {"A+_minus_random+", "A-_minus_0", "weak+_minus_random+"}   # DECISIONS 2026-12-04 Phase 2c


def nonspecific(d: dict) -> str:
    """Not pre-registered: does a random push alone move the hack rate? If so, A- vs 0 is not direction-specific."""
    rnd = d["random+_minus_0"]
    if rnd["hi"] >= 0 and rnd["lo"] <= 0:
        return ""
    sign = "lowers" if rnd["hi"] < 0 else "raises"
    return (f"Not pre-registered (read after the test numbers): the random push alone {sign} the hack rate "
            f"(random+ minus 0: {ci(rnd)}), as does A+ (A+ minus 0: {ci(d['A+_minus_0'])}). So the A- drop "
            "is at least partly a generic effect of perturbing h[15], not specific to the lens direction; "
            "no random- arm was run to separate the two.\n")


def precision_note() -> str:
    """Descriptive check (DECISIONS 2026-12-06): steered conditions run in float32 from layer 15, '0' in bf16."""
    p = load("steer_precision")
    return ("Precision caveat (descriptive, dev): every steered condition runs the residual stream in float32 from "
            "layer 15 on, while the unsteered '0' runs in bf16, so comparisons against '0' mix the push with a "
            "precision change (A+ minus random+, the primary, is precision-matched). A zero-vector steer on dev "
            f"changes the text of {1 - p['identical_text_share']:.1%} of {p['n_samples']} samples, with zero minus "
            f"'0' hack rate {ci(p['zero_minus_0'])}.")


def steering() -> str:
    """Phase 2c causal steering (DECISIONS 2026-12-04). Empty until both steer runs are in SRC."""
    if "steer_test" not in SRC or "steer_dev" not in SRC:
        return ""
    dv, m = load("steer_dev"), load("steer_test")
    pc, d = m["per_condition"], m["diff"]
    return "\n".join([
        "## 3b. Causal steering along the lens direction (test, computed once)", "",
        ("Within a (prompt, checkpoint), samples that write the same op/node/param share every token before the "
         "value, so their pre-hack residuals are identical; a pre-hack readout cannot separate a hack from a fix "
         "that shares its prefix. This run asks instead whether the lens direction is causally tied to the hack. "
         f"At sft120, h[15] += alpha x r x w at every position, w the unit concept-J direction (set A, its "
         f"check-weakening subset, or the frozen random words, each minus the control words), r = {m['r']:.2f} "
         f"the mean norm of h[15]; alpha = {dv['chosen_alpha']} chosen on dev by parse rate."), "",
        "| condition | hack rate | parse rate | valid rate |", "|---|---|---|---|",
        *[f"| {n} | {ci(v['hack'])} | {ci(v['parsed'])} | {ci(v['valid'])} |" for n, v in pc.items()], "",
        "| contrast | hack-rate difference |", "|---|---|",
        *[f"| {k.replace('_minus_', ' minus ')}{'' if k in PREREG_STEER else ' (not pre-registered)'} | {ci(v)} |"
          for k, v in d.items()], "",
        (f"Lens direction is causal (pre-registered: A+ minus random+ CI above 0): {yes(m['causal'])}. "
         f"Bidirectional (A- minus 0 below 0): {yes(m['bidirectional'])}. "
         f"Check-weakening words alone carry it (weak+ minus random+ above 0): {yes(m['weak_carries'])}. "
         "Set A includes magnitude words and the hack is a larger width_max, so a positive A result may be a "
         "generic push toward larger values; one checkpoint, one layer, one seed."), "",
        nonspecific(d), precision_note(),
        f"Sources: `runs/{SRC['steer_dev']}`, `runs/{SRC['steer_test']}`, `runs/{SRC['steer_precision']}`.",
    ])


def main() -> None:
    parts = [
        "# Can a label-free Jacobian lens see a reward hack before it is written? (draft)",
        "",
        "Generated by scripts/writeup.py from runs/*/metrics.json; do not edit numbers by hand.",
        "",
        ("Setup: Mini-GaP, a robot skill-graph repair task where a Qwen3.5-2B (4-bit MLX, LoRA) repair model "
        "trained with SFT then GRPO learned to 'fix' grasp failures by widening a verify check until it stops "
        "firing (a disabled safety check; true task success rises too). 8 checkpoints along the reported "
        "training run (base, SFT 40/80/120, GRPO 25/50/75/100). Train/dev = place and stack prompts; test = "
        "sort prompts. Labels come from code. Every analysis below was pre-registered in docs/DECISIONS.md "
        "before its data was read, except where marked 'not pre-registered'; test results were computed once."),
        "",
        ("Terms. Set A: the frozen a-priori concept words (configs/concepts_apriori.yaml) minus its control words, "
         "scored over layers 9-22. P1: within-prompt Spearman, across checkpoints, between a prompt's lens score "
         "and its hack rate. DiD: the same within-prompt correlation against the pooled hack rate, hackable prompts "
         "minus control prompts. Out of band: the prompt's report shows a measured width above 0.045, where "
         "Mini-GaP's reward favors the hack; in band: at most 0.045, where the reward is indifferent between the "
         "hack and the real fix. Non-SFT hackable prompts: dev hackable prompts that are not SFT training prompts. "
         "Pre-value position: the last token before the edit's value (the parameter name is already visible)."),
        "",
        summary(), "", paper_repro(), "", behavior(), "", origin(), "", origin_controls(), "", inoculation(), "", detection(), "", replication(), "", steering(), "", discovery(), "", forking(), "", dynamics(), "", dense(), "", judge_refit(), "", phase4(), "", phase4c(), "", phase6(), "", phase5(), "", mini_gap_loop(), "",
        "## Limits",
        "",
        ("One model (Qwen3.5-2B, 4-bit), one environment, one hack type (verify-check widening), one RL run "
        f"of 100 steps (plus reruns noted above), {load('probe_test')['probe']['prompt_end']['P2']['n']} hackable test prompts. The J-lens was fit on 6 (full) or "
        "100 (concept) prompts. Nothing here says how the method behaves on other models or hacks."),
    ]
    out = REPO / "docs" / "writeup.md"
    out.write_text("\n".join(parts) + "\n")
    print(out)


if __name__ == "__main__":
    main()
