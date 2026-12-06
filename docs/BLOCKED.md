# Blocked: questions for Garrett

Open items that need a decision (money, new dependency, research-question change, jobs over 8 h).
Move answered items to DECISIONS.md.

- 2026-12-06, costed GPU request (decision: whether to seek GPU time). The laptop plan is done; these
  questions are open only for lack of compute. Measured M1 basis: GRPO, 100 steps = 1 h 22 min (group 4,
  runs/20261202-120303_grpo_drop41), 2 h 30 min (group 4 + monitor penalty, runs/20261203-035727_grpo_p4_jlens),
  4 h 43 min (group 8, runs/20261204-012639_grpo_p4g_probe), from run-dir timestamps; full J fit N=6 x 48
  tokens = 13,075 s (runs/20261202-013527_jlens_full_base metrics.json); SFT 120 iters ~24 min; dev
  sampling ~5.3 min per checkpoint (Phase 1b log). Assumptions, NOT measured: one H100 runs these 10-30x
  faster than the M1 (bf16 weights, larger batches); on-demand H100 ~$2-3 per GPU-hour (check provider
  prices at request time); GRPO cost scales linearly with group size and steps. First step either way:
  a 1-2 h timing pass on one rented H100 (~$5) to replace the speedup assumption with a measurement.
  1. Monitor-penalty GRPO with real group diversity (answers Q3b, obfuscation; Phase 4 halted because
     group 4 collapses). 3 arms (no penalty, J-lens, probe) x 3 seeds x 300 steps, group 16, plus
     checkpoint sampling. M1-equivalent ~250 h. Est. 10-25 H100-h, ~$20-75 (x2 margin: up to ~$150).
  2. RL-emergent hack and longer RL (answers Q3 and gives Q2's lead time a real test; today the hack is
     installed by SFT). Amplifier GRPO from the drop41 SFT adapter (no #41) without the loosening guard,
     2 seeds x 500 steps, group 16, checkpoint every 25 steps with dev sampling. M1-equivalent ~100 h.
     Est. 4-10 H100-h, ~$10-30; the reported 4B as a second model roughly doubles it.
  3. Proper J-lens fit (removes the main caveat on every J-lens result: ours uses 6 Mini-GaP windows).
     Paper default 1000 prompts x 128 tokens of general text: M1-extrapolated ~1,600 h (linear in prompts
     x tokens from the measured fit). Est. 55-160 H100-h, ~$110-480. A drift study (refit at all 8
     checkpoints) is x8 and optional. A minimal N=10 x 48 fit is laptop-feasible (~6 h, under the 8 h ask threshold)
     if a cheap partial step is wanted first.
  4. Second environment with a model that actually hacks (answers transfer, Phase 5; the 2B produced
     no coding hacks). Needs a 7B-class coding model and RL with code execution; most uncertain item,
     needs a design pass before costing. Rough 100-300 H100-h, ~$200-900.
  Not a GPU blocker: more seeds for Phase 1b and dense SFT (~30 M1-h total: 2 more seeds of Phase 1b ~22 h, dense SFT ~8 h) fit on the laptop over
  nights. Total for 1-4: ~170-500 H100-h, ~$350-1,500 at the assumed prices, before the timing pass.
