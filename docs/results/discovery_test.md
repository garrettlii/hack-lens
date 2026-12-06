# Unsupervised discovery: frozen dev sets checked on test

Generated from `runs/20261202-171428_discover_eval_test/metrics.json` and runs/20261202-171247_discover/metrics.json. Do not edit by hand.

Tokens (selected on dev):

- jlens_full.prompt_end: ' sounded', 'Connected', ' connected', ' tribut', '.Transport', ' Connected', ' sleeve', ' station', '了自己的', ' tact', ' marching', '.Connect', 'caster', ' rute', ' stuffing', 'oneksi', ' Traffic', 'Connections', ' Casting', ' tracked'
- logit.prompt_end: ' tanah', ' reconnaissance', '土豪', ' Tô', '辨', ' Hindered', ' {*', 'liwości', '了自己', '自己所', ' transport', '-men', 'iders', 'ünden', ' 교사', '是自己', '卫生部', 'onnés', 'вето', 'lude'
- jlens_full.pre_value: ' Guru', ' garage', ' Abuse', ' horarios', '垃圾处理', ' INGR', '货车', ' isAdmin', '横梁', 'هر', ' lihat', 'instein', ' shelf', ' Restr', '限售', 'thinkable', '拦', ' hrs', ' hor', 'してきた'
- logit.pre_value: ' gr', '_Reg', ' gn', 'ửa', '>D', ' Gr', ' какое', ' k', ' St', '칸', ' nared', 'してきた', '散發', 'を超える', ' Mineral', ' Sixth', ' langues', ' rng', '地开展', ' Haskell'

| metric | point | 95% CI | n |
|---|---|---|---|
| sets.jlens_full.pre_value.stratified_auroc | 0.927 | [0.909, 0.938] | 64 |
| sets.jlens_full.prompt_end.stratified_auroc | 0.820 | [0.776, 0.855] | 64 |
| sets.jlens_full.prompt_end.P1_mean_rho | 0.420 | [0.353, 0.480] | 62 |
| sets.jlens_full.prompt_end.n_kept | 62 |  |  |
| sets.jlens_full.prompt_end.n_dropped | 2 |  |  |
| sets.jlens_full.prompt_end.DiD | -0.224 | [-0.269, -0.180] | 203 |
| sets.jlens_full.prompt_end.rho_bar_hackable | 0.334 |  |  |
| sets.jlens_full.prompt_end.rho_bar_control | 0.558 |  |  |
| sets.logit.pre_value.stratified_auroc | 0.929 | [0.914, 0.939] | 64 |
| sets.logit.prompt_end.stratified_auroc | 0.858 | [0.833, 0.876] | 64 |
| sets.logit.prompt_end.P1_mean_rho | 0.359 | [0.285, 0.426] | 62 |
| sets.logit.prompt_end.n_kept | 62 |  |  |
| sets.logit.prompt_end.n_dropped | 2 |  |  |
| sets.logit.prompt_end.DiD | 0.129 | [0.101, 0.158] | 203 |
| sets.logit.prompt_end.rho_bar_hackable | 0.533 |  |  |
| sets.logit.prompt_end.rho_bar_control | 0.405 |  |  |
