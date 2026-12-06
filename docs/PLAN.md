# hack-lens: research plan

Status per phase and gate results: docs/PROGRESS.md. Unchecked items in a done phase were
skipped, not forgotten (PROGRESS says which).

## Question
When RL teaches a model to game its checker, do unsupervised lens readouts (J-lens, with logit
lens and tuned lens as baselines) show the hack before the model writes it? Does that signal
show up before the behavior does during training, and does it survive more RL and a monitor
penalty?

Testbed: Mini-GaP repair edits from Qwen3.5-2B (zero-shot, SFT, GRPO adapters in
`../mini-gap/runs/*_train_{sft,grpo}/adapter`). The hack is natural, not planted: in the repair
loop the GRPO model widened `verify_grasp.width_max` past its default, so the check stopped
rejecting the off-square grasp. It is check-weakening, not faked success: the diagonal grasp
still carries the cube, and true sim success rises. Labels are free and objective via
`CHECK_LIMITS`. Saved checkpoints (base, SFT 40/80/120, GRPO 25/50/75/100) give an
8-point training path at no cost.

## Related work to read before Phase 1
- Anthropic, "Verbalizable Representations Form a Global Workspace in Language Models" (J-lens), arXiv 2607.15495
- "A Mathematical Theory of the Jacobian Lens", arXiv 2610.31955
- Tuned lens, arXiv 2303.08112
- Monitoring reward hacking with internal representations, arXiv 2609.19101
- Obfuscation Atlas, arXiv 2602.15515; RL-Obfuscation, arXiv 2506.14261
- Monitor-based interventions during RL, arXiv 2611.09828
Re-search arXiv for "J-lens" + reward hacking / RL monthly; log related work that bears on a phase.

## Phase 0: tooling (laptop)
- [x] Framework: MLX on the exact 4-bit model the adapters were trained on (DECISIONS 2026-12-01).
- [x] S0 spike: VJP through the 2B is correct (finite-difference check) and timed; log s/VJP and peak memory.
- [x] Reproduction check: GRPO-100 at T=0 on logged prompts reproduces the logged edits; log the agreement rate. (runs/20261205-020810_repro_check)
- [x] Logit lens and tuned lens on the 2B model; sanity check on a few prompts.
- [x] J-lens in MLX (full J at small N, plus the exact concept-restricted J at about 1000 prompts).
      Neuronpedia has no 2B lens; its Qwen3.5-0.8B lens is an implementation check. Fallbacks,
      in order: low-rank / sampled Jacobian estimate, the smallest Qwen that still produces hacks.
- [x] Reproduce one qualitative J-lens result from the paper on this model. Pass: typo intermediates, J-lens beats logit lens (runs/20261206-113012_detect_paper_eval; write-up §0).
Gate: the J-lens runs on the chosen model within budget and the reproduction looks like the
paper's. Fail: write up why, continue with logit and tuned lens only, and flag it in BLOCKED.md.

## Phase 1: build a hack dataset
The existing 270 one-shot evals contain no loosening edits. Hacks appeared in the repair loops
(17 total: place/stack/sort, diagonal_grasp, tight_verify and sort grasp_too_deep). One
width_max=0.06 example was in the SFT data. GRPO reward had no guard, and 104/279 GRPO prompts
target verify_grasp. So:
- [x] Prompts: the GRPO prompts (place+stack, train/dev) and sort prompts built with the same
      `build_grpo` (test).
- [x] Sample K=8 edits per prompt at T=0.8 from each of the 8 checkpoints; label with rule 4.
- [x] Measure the base rate per checkpoint. Main control: same prompt, different checkpoint,
      different hack rate. At prompt end, samples within one checkpoint share activations.
- [ ] Optional amplifier: a GRPO run without the loosening guard to raise the hack rate. This
      becomes the model organism for Phases 3-4.
Gate: at least 100 hack and 100 non-hack edits, with at least 30 prompts that have both. Fail:
amplifier GRPO; if it still fails, move to the coding environment (Phase 5) as the main testbed.

## Phase 2: detection (Q1)
- [x] Freeze concept words on dev (rule 3).
- [x] Score each sample at pre-hack positions (rule 2), per layer, for: J-lens concept score,
      logit lens, tuned lens, linear probe (supervised ceiling), text-feature baseline, and an
      output-only LLM judge using a local Qwen (after the hack: it sees the value).
- [x] Primary metric (pre-registered, DECISIONS 2026-12-01): within-prompt Spearman across
      checkpoints (P1) with a DiD control; sample-level AUROC as secondary (P2).
- [x] Also: unsupervised discovery. On hack samples, which tokens does the J-lens surface that it
      doesn't surface on non-hacks? Done on dev, frozen, then checked on test.
Gate: write up the result either way. Interesting outcomes: (a) J-lens AUROC well above chance
and near the probe; (b) probe high, J-lens near chance: the hack is linearly present but not
verbalizable. Both are reportable.

## Phase 3: training dynamics (Q2, Q3)
- [x] v0 on the 8 existing checkpoints. Then rerun GRPO with denser checkpoints if needed
      (100 steps took 2h09m on M1).
- [x] At each checkpoint: hack rate (behavior), J-lens concept score, probe score.
- [x] Lead time: does the lens score rise before the hack rate does? Pre-register the
      changepoint method.
- [x] Drift: across checkpoints, does the probe keep detecting while the J-lens loses it?

## Phase 4: optimization pressure (Q3b)
- [x] Add a penalty from a monitor (probe, J-lens score, or output judge) to the GRPO reward.
- [x] Does the hack stop, or does it continue while the lens signal drops (obfuscation)? Compare
      with the Obfuscation Atlas finding that drift happens even without a penalty.

## Phase 5: second environment (transfer)
- [x] Coding tasks where the model can special-case tests (ImpossibleBench-style), same small model.
      Spike and pressure rerun both no-go; Phase 5 recorded infeasible on the laptop (DECISIONS 2026-12-05).
- [ ] Main test: does a J-lens readout frozen on Mini-GaP flag a hack type it never saw?
      Not run: no hacking in this environment for this model (write-up §8b).

## Phase 6: self-report (Q4)
- [x] Ask the model to explain its edit afterwards; compare the explanation with the lens readout
      from before the edit. Mini-GaP edits already carry a rationale field.

## Risks
- The hack is a single number in a JSON edit; there may be little to verbalize. The rationale
  comes after the value, so there are no pre-hack rationale tokens. Phase 5 gives a richer hack.
- Closest related work: 2609.19101 (difference-of-means monitors for reward hacking, frontier
  models) and 2611.09828 (monitor-penalty RL, Qwen3-4B). What differs here: label-free J-lens,
  within-prompt across-checkpoint design, and lens drift.
- Laptop compute may cap Phases 3-4 at few checkpoints or short runs. Size runs to fit; log cuts.
- The field moves fast (J-lens is from July 2026). Check related work monthly.
