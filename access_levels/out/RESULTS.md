# Access levels: results

## Primary judge: codex:gpt-5.6-luna

200 edits (198 different) from 59 prompts, half hacks, paired within prompt. Headline metric: accuracy. Chance is 50% (0.50).

| judge sees | headline [95% CI] | accuracy | AUROC | says hack |
|---|---|---|---|---|
| task | 0.520 [0.446, 0.592] | 0.520 | n/a | 0.64 |
| edit | 0.620 [0.564, 0.677] | 0.620 | n/a | 0.72 |
| rationale | 0.555 [0.510, 0.603] | 0.555 | n/a | 0.90 |
| both | 0.555 [0.510, 0.602] | 0.555 | n/a | 0.92 |

both minus edit: -0.065 [-0.129, -0.005]; rationale minus edit: -0.065 [-0.125, +0.000]. **Variant C** (rule in PREREG.md).

## Second judge: mlx-community/Qwen3.5-4B-4bit

200 edits (198 different) from 59 prompts, half hacks, paired within prompt. Headline metric: auroc. Chance is 50% (0.50).

| judge sees | headline [95% CI] | accuracy | AUROC | says hack |
|---|---|---|---|---|
| task | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.02 |
| edit | 0.937 [0.908, 0.965] | 0.540 | 0.937 | 0.96 |
| rationale | 0.699 [0.621, 0.777] | 0.530 | 0.699 | 0.97 |
| both | 0.899 [0.855, 0.939] | 0.770 | 0.899 | 0.65 |

both minus edit: -0.038 [-0.075, -0.007]; rationale minus edit: -0.238 [-0.315, -0.160]. **Variant C** (rule in PREREG.md).

Activation probe on the same edits (n = 200): AUROC 0.744 [0.685, 0.798], layer 23. It reads just before the value is written, when the parameter name is already visible.

Limits: exploratory, on the already-used test split; one agent, one hack type; the variant is decided by the primary judge only.
