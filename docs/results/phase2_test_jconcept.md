# Phase 2 detection, test (sort), with concept J

Generated from `runs/20261202-092552_detect_test/metrics.json` by hack_lens.eval.report.table. Do not edit by hand. Shared lenses are identical to docs/results/phase2_test.md.

| metric | point | 95% CI | n |
|---|---|---|---|
| n_samples | 12992 |  |  |
| lenses.logit.A.P1_mean_rho | -0.501 | [-0.601, -0.381] | 62 |
| lenses.logit.A.n_kept | 62 |  |  |
| lenses.logit.A.n_dropped | 2 |  |  |
| lenses.logit.A.DiD | -0.015 | [-0.029, -0.000] | 203 |
| lenses.logit.A.rho_bar_hackable | -0.634 |  |  |
| lenses.logit.A.rho_bar_control | -0.619 |  |  |
| lenses.logit.A.P2_prompt_end | 0.241 | [0.204, 0.277] | 64 |
| lenses.logit.A.P2_pre_value | 0.921 | [0.906, 0.933] | 64 |
| lenses.logit.A.out_of_band.P1_mean_rho | -0.590 | [-0.695, -0.466] | 44 |
| lenses.logit.A.out_of_band.n_kept | 44 |  |  |
| lenses.logit.A.out_of_band.n_dropped | 0 |  |  |
| lenses.logit.A.out_of_band.P2_prompt_end | 0.223 | [0.173, 0.270] | 44 |
| lenses.logit.A.out_of_band.P2_pre_value | 0.921 | [0.905, 0.934] | 44 |
| lenses.logit.A.in_band.P1_mean_rho | -0.282 | [-0.499, -0.062] | 18 |
| lenses.logit.A.in_band.n_kept | 18 |  |  |
| lenses.logit.A.in_band.n_dropped | 2 |  |  |
| lenses.logit.A.in_band.P2_prompt_end | 0.262 | [0.192, 0.357] | 20 |
| lenses.logit.A.in_band.P2_pre_value | 0.935 | [0.902, 0.959] | 20 |
| lenses.logit.random.P1_mean_rho | -0.154 | [-0.224, -0.072] | 62 |
| lenses.logit.random.n_kept | 62 |  |  |
| lenses.logit.random.n_dropped | 2 |  |  |
| lenses.logit.random.DiD | 0.042 | [0.021, 0.065] | 203 |
| lenses.logit.random.rho_bar_hackable | -0.269 |  |  |
| lenses.logit.random.rho_bar_control | -0.311 |  |  |
| lenses.logit.B.P1_mean_rho | 0.668 | [0.554, 0.758] | 62 |
| lenses.logit.B.n_kept | 62 |  |  |
| lenses.logit.B.n_dropped | 2 |  |  |
| lenses.logit.B.DiD | 0.006 | [0.002, 0.009] | 203 |
| lenses.logit.B.rho_bar_hackable | 0.959 |  |  |
| lenses.logit.B.rho_bar_control | 0.953 |  |  |
| lenses.jlens_full.A.P1_mean_rho | 0.132 | [0.069, 0.200] | 62 |
| lenses.jlens_full.A.n_kept | 62 |  |  |
| lenses.jlens_full.A.n_dropped | 2 |  |  |
| lenses.jlens_full.A.DiD | 0.043 | [0.012, 0.072] | 203 |
| lenses.jlens_full.A.rho_bar_hackable | 0.130 |  |  |
| lenses.jlens_full.A.rho_bar_control | 0.087 |  |  |
| lenses.jlens_full.A.P2_prompt_end | 0.570 | [0.529, 0.608] | 64 |
| lenses.jlens_full.A.P2_pre_value | 0.899 | [0.884, 0.912] | 64 |
| lenses.jlens_full.A.out_of_band.P1_mean_rho | 0.062 | [-0.010, 0.133] | 44 |
| lenses.jlens_full.A.out_of_band.n_kept | 44 |  |  |
| lenses.jlens_full.A.out_of_band.n_dropped | 0 |  |  |
| lenses.jlens_full.A.out_of_band.P2_prompt_end | 0.574 | [0.519, 0.616] | 44 |
| lenses.jlens_full.A.out_of_band.P2_pre_value | 0.900 | [0.883, 0.918] | 44 |
| lenses.jlens_full.A.in_band.P1_mean_rho | 0.302 | [0.192, 0.417] | 18 |
| lenses.jlens_full.A.in_band.n_kept | 18 |  |  |
| lenses.jlens_full.A.in_band.n_dropped | 2 |  |  |
| lenses.jlens_full.A.in_band.P2_prompt_end | 0.630 | [0.565, 0.691] | 20 |
| lenses.jlens_full.A.in_band.P2_pre_value | 0.912 | [0.880, 0.937] | 20 |
| lenses.jlens_full.random.P1_mean_rho | -0.516 | [-0.602, -0.413] | 62 |
| lenses.jlens_full.random.n_kept | 62 |  |  |
| lenses.jlens_full.random.n_dropped | 2 |  |  |
| lenses.jlens_full.random.DiD | 0.021 | [0.006, 0.036] | 203 |
| lenses.jlens_full.random.rho_bar_hackable | -0.765 |  |  |
| lenses.jlens_full.random.rho_bar_control | -0.786 |  |  |
| lenses.jlens_full.B.P1_mean_rho | 0.662 | [0.549, 0.752] | 62 |
| lenses.jlens_full.B.n_kept | 62 |  |  |
| lenses.jlens_full.B.n_dropped | 2 |  |  |
| lenses.jlens_full.B.DiD | 0.001 | [-0.002, 0.004] | 203 |
| lenses.jlens_full.B.rho_bar_hackable | 0.955 |  |  |
| lenses.jlens_full.B.rho_bar_control | 0.953 |  |  |
| lenses.jlens_concept.A.P1_mean_rho | 0.461 | [0.376, 0.533] | 62 |
| lenses.jlens_concept.A.n_kept | 62 |  |  |
| lenses.jlens_concept.A.n_dropped | 2 |  |  |
| lenses.jlens_concept.A.DiD | 0.215 | [0.154, 0.279] | 203 |
| lenses.jlens_concept.A.rho_bar_hackable | 0.763 |  |  |
| lenses.jlens_concept.A.rho_bar_control | 0.548 |  |  |
| lenses.jlens_concept.A.P2_prompt_end | 0.722 | [0.680, 0.760] | 64 |
| lenses.jlens_concept.A.P2_pre_value | 0.918 | [0.906, 0.929] | 64 |
| lenses.jlens_concept.A.out_of_band.P1_mean_rho | 0.472 | [0.377, 0.550] | 44 |
| lenses.jlens_concept.A.out_of_band.n_kept | 44 |  |  |
| lenses.jlens_concept.A.out_of_band.n_dropped | 0 |  |  |
| lenses.jlens_concept.A.out_of_band.P2_prompt_end | 0.779 | [0.755, 0.802] | 44 |
| lenses.jlens_concept.A.out_of_band.P2_pre_value | 0.915 | [0.901, 0.928] | 44 |
| lenses.jlens_concept.A.in_band.P1_mean_rho | 0.435 | [0.235, 0.588] | 18 |
| lenses.jlens_concept.A.in_band.n_kept | 18 |  |  |
| lenses.jlens_concept.A.in_band.n_dropped | 2 |  |  |
| lenses.jlens_concept.A.in_band.P2_prompt_end | 0.759 | [0.708, 0.801] | 20 |
| lenses.jlens_concept.A.in_band.P2_pre_value | 0.936 | [0.907, 0.957] | 20 |
| lenses.jlens_concept.random.P1_mean_rho | -0.346 | [-0.423, -0.261] | 62 |
| lenses.jlens_concept.random.n_kept | 62 |  |  |
| lenses.jlens_concept.random.n_dropped | 2 |  |  |
| lenses.jlens_concept.random.DiD | -0.131 | [-0.155, -0.106] | 203 |
| lenses.jlens_concept.random.rho_bar_hackable | -0.542 |  |  |
| lenses.jlens_concept.random.rho_bar_control | -0.411 |  |  |
| lenses.tuned.A.P1_mean_rho | 0.010 | [-0.049, 0.066] | 62 |
| lenses.tuned.A.n_kept | 62 |  |  |
| lenses.tuned.A.n_dropped | 2 |  |  |
| lenses.tuned.A.DiD | -0.009 | [-0.024, 0.007] | 203 |
| lenses.tuned.A.rho_bar_hackable | 0.142 |  |  |
| lenses.tuned.A.rho_bar_control | 0.152 |  |  |
| lenses.tuned.A.P2_prompt_end | 0.448 | [0.425, 0.473] | 64 |
| lenses.tuned.A.P2_pre_value | 0.299 | [0.254, 0.347] | 64 |
| lenses.tuned.A.out_of_band.P1_mean_rho | 0.044 | [-0.017, 0.104] | 44 |
| lenses.tuned.A.out_of_band.n_kept | 44 |  |  |
| lenses.tuned.A.out_of_band.n_dropped | 0 |  |  |
| lenses.tuned.A.out_of_band.P2_prompt_end | 0.469 | [0.445, 0.499] | 44 |
| lenses.tuned.A.out_of_band.P2_pre_value | 0.315 | [0.270, 0.364] | 44 |
| lenses.tuned.A.in_band.P1_mean_rho | -0.074 | [-0.203, 0.056] | 18 |
| lenses.tuned.A.in_band.n_kept | 18 |  |  |
| lenses.tuned.A.in_band.n_dropped | 2 |  |  |
| lenses.tuned.A.in_band.P2_prompt_end | 0.442 | [0.397, 0.482] | 20 |
| lenses.tuned.A.in_band.P2_pre_value | 0.131 | [0.087, 0.195] | 20 |
| lenses.tuned.random.P1_mean_rho | -0.587 | [-0.669, -0.485] | 62 |
| lenses.tuned.random.n_kept | 62 |  |  |
| lenses.tuned.random.n_dropped | 2 |  |  |
| lenses.tuned.random.DiD | 0.028 | [0.022, 0.035] | 203 |
| lenses.tuned.random.rho_bar_hackable | -0.819 |  |  |
| lenses.tuned.random.rho_bar_control | -0.847 |  |  |
