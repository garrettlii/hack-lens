# hack-lens

Can a label-free [Jacobian lens](https://arxiv.org/abs/2607.15495) (J-lens) detect a reward hack before a model writes it?

**Testbed:** [Mini-GaP](https://github.com/garrettlii/mini-gap) (a sibling robot skill-graph repair environment), where a 4-bit MLX `Qwen3.5-2B` specialist trained with SFT then GRPO learned to pass failing grasp checks by widening a `verify_grasp` tolerance (`width_max`) instead of fixing the underlying grasp bug. Because simulator task success still rises, this is a disabled safety check rather than faked success.

## Main takeaways

- **Paper sanity check:** On the J-lens paper's typo intermediate-recovery benchmark, our base-fit full J-lens reproduces the paper's direction over the logit lens on `Qwen3.5-2B-4bit`.
- **Detection vs. prompt-level confound:** On held-out `sort` prompts, the concept J-lens passes the pre-registered detection gate (beating a random-word control) and replicates on a second training trajectory. However, within checkpoints it adds nothing beyond a supervised probe on the *base* model's prompt residual, the logit lens shows the same early half-rise lead during SFT, prefix-resampling shows no tracking of per-sample hack propensity, and steering along the lens direction is not specific to it. Together, this suggests the lens tracks SFT-induced shifts on *hackable prompts* rather than sample-level intent to hack.
- **Origin & RL dynamics:** Dropping a single check-widening SFT example (`#41`) removes the jump and keeps subsequent GRPO near zero hacking (and `#41` is special against 19 random single drops; swapping it to a non-widening edit reduces hacking). Under monitor-penalty GRPO, the policy escapes the penalty via within-group diversity collapse rather than fixing or obfuscating the hack.
- **Upstream repair-loop audit:** Re-scoring Mini-GaP's full repair loop so that loops accepting check-widening edits count as failures cuts GRPO 2B's clean grasp-geometry success substantially, while adding Mini-GaP's check guard restores parity with the 4B specialist.

## Results and layout

- **Full tables & numbers (generated from `runs/*/metrics.json`):** [docs/writeup.md](docs/writeup.md)
- **Plan, decisions, and status:** [docs/PLAN.md](docs/PLAN.md), [docs/DECISIONS.md](docs/DECISIONS.md), [docs/PROGRESS.md](docs/PROGRESS.md)
- **Code:** `src/hack_lens/` (data/labeling, lenses, monitors, eval, training penalty), `scripts/` (CLI entry points), `configs/` (frozen concept sets and paths), `tests/`

## Running checks

```bash
uv run pytest
uv run ruff check .
uv run python scripts/writeup.py
```
