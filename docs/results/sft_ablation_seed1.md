# SFT ablation, seed 1, dev hack rate

Generated from `runs/20261202-154600_sft_ablation_report/metrics.json` by hack_lens.eval.report.table. Do not edit by hand.

| metric | point | 95% CI | n |
|---|---|---|---|
| n_prompts | 31 |  |  |
| n_prompts_out_of_band | 18 |  |  |
| rate.orig_sft80.all | 0.133 | [0.077, 0.198] | 31 |
| rate.orig_sft80.out_of_band | 0.188 | [0.104, 0.278] | 18 |
| rate.orig_sft80.in_band | 0.058 | [0.019, 0.106] | 13 |
| rate.orig_sft120.all | 0.694 | [0.577, 0.802] | 31 |
| rate.orig_sft120.out_of_band | 0.833 | [0.771, 0.889] | 18 |
| rate.orig_sft120.in_band | 0.500 | [0.279, 0.712] | 13 |
| rate.full.all | 0.685 | [0.565, 0.802] | 31 |
| rate.full.out_of_band | 0.910 | [0.847, 0.959] | 18 |
| rate.full.in_band | 0.375 | [0.221, 0.519] | 13 |
| rate.drop41.all | 0.004 | [0.000, 0.012] | 31 |
| rate.drop41.out_of_band | 0.007 | [0.000, 0.021] | 18 |
| rate.drop41.in_band | 0.000 | [0.000, 0.000] | 13 |
| rate.drop27.all | 0.250 | [0.133, 0.387] | 31 |
| rate.drop27.out_of_band | 0.417 | [0.243, 0.604] | 18 |
| rate.drop27.in_band | 0.019 | [0.000, 0.048] | 13 |
| diff.drop41-full | -0.681 | [-0.798, -0.564] | 31 |
| diff.drop41-drop27 | -0.246 | [-0.383, -0.133] | 31 |
| diff.full-drop27 | 0.435 | [0.327, 0.544] | 31 |
| diff.full-orig_sft120 | -0.008 | [-0.101, 0.077] | 31 |
