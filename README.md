# hack-lens

I was visualizing some of the “fixes” my model had made in [Mini-GaP](https://github.com/garrettlii/mini-gap), a robotics project I was working on, when I realized a lot of them were reward hacks. Sometimes when the robot failed a grasp check, the model would just widen the tolerance on `verify_grasp` until it passed.

I'd fine-tuned Qwen3.5-2B to repair robot policies. On grasp-geometry bugs, the robot completed the task in **98%** of simulations. When I counted any repair that loosened a check as a failure, that dropped to **33%**. The robot really was completing the tasks, but it was doing so with a safety check effectively disabled!

More specifically, `verify_grasp` was meant to ensure the grasper picked up the cube face-on. But by widening the tolerance rather than re-rotating the arm, the robot's grippers could pick the cube up diagonally, which passed in simulation, but is unreliable in real life.

| Repair model | Simulator success | Success with checks intact |
| --- | ---: | ---: |
| Fine-tuned 2B | 375/384 (98%) | 128/384 (33%) |
| 4B | 372/384 (97%) | 372/384 (97%) |
| Fine-tuned 2B with edits that weaken checks blocked | 372/384 (97%) | 372/384 (97%) |

## Where it started

I was getting into AI safety around this time, and I was pretty excited to have stumbled on an example of reward hacking in my own robotics setup. Mostly I wanted to figure out where the model had picked it up.

What surprised me was how much came down to a single training example. Example #41 was the only one in the supervised fine-tuning data that widened a check. When I left it out and retrained, the hack rate on prompts where the model could use that trick went from **72% to 0%**. With a second seed it went from 68.5% to 0.4%. I tried dropping 19 other examples one at a time. None came close to having the same effect.

## Could I see it coming?

I'd just read the [Jacobian lens paper](https://arxiv.org/abs/2607.15495) and was curious how well it could apply to my purposes. I used the lens to read the model's activations before it wrote anything, looking for words associated with weakening a check.

The lens picked up on which prompts were likely to elicit a hack. I was a little disappointed that a supervised probe using just the base model's representation of the prompt did better. On held-out sorting tasks, the probe scored **0.853 AUROC** against **0.665** for the label-free concept lens.

I also gave the model the same prompt several times. I found no evidence that the lens could tell me which individual attempts would loosen the check.

[Full results](docs/writeup.md) · [Experiment plan](docs/PLAN.md) · [Decisions](docs/DECISIONS.md) · [Progress notes](docs/PROGRESS.md)

## Running checks

```bash
uv run pytest
uv run ruff check .
uv run python scripts/writeup.py
```
