# R2-5 held-out benchmark: results of the pre-specified analysis

Analysis environment: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1.

## Summary

- H1a (arc - data, GPT): mean difference +0.102 [+0.086, +0.118], Holm p = 1.92e-13, passed; networks above the margin 4/4.
- H1b (arc - boot_upd, GPT): mean difference +0.072 [+0.059, +0.086], Holm p = 6.45e-12, passed; networks above the margin 4/4.
- H2 (arc - soft, GPT, margin -0.02): mean difference +0.033 [+0.019, +0.047], Holm p = 9.92e-09, passed; networks above the margin 4/4.
- H3a rho=0.75 (arc - legacy_soft_c0.75, rho=0.75): mean difference +0.093 [+0.078, +0.109], Holm p = 7.39e-12, passed; networks above the margin 3/4.
- H3a random (arc - legacy_soft_c0.75, random): mean difference +0.138 [+0.120, +0.156], Holm p = 5.99e-14, passed; networks above the margin 3/4.
- H3a reversed (arc - legacy_soft_c0.75, reversed): mean difference +0.461 [+0.418, +0.502], Holm p = 7.7e-15, passed; networks above the margin 4/4.
- H3b rho=0.75 (arc - boot_upd, rho=0.75, margin -0.05): mean difference +0.030 [+0.021, +0.039], Holm p = 2.3e-16, passed; networks above the margin 4/4.
- H3b random (arc - boot_upd, random, margin -0.05): mean difference +0.018 [+0.009, +0.026], Holm p = 4.97e-17, passed; networks above the margin 4/4.
- H3b reversed (arc - boot_upd, reversed, margin -0.05): mean difference +0.035 [+0.014, +0.054], Holm p = 3.16e-08, passed; networks above the margin 3/4.
- H4 rho=0 (arc - legacy_soft_c0.75, rho=0, margin -0.02): mean difference -0.011 [-0.018, -0.005], Holm p = 5.06e-10, passed; networks above the margin 3/4.
- H4 rho=0.15 (arc - legacy_soft_c0.75, rho=0.15, margin -0.02): mean difference -0.006 [-0.014, +0.001], Holm p = 3.16e-08, passed; networks above the margin 3/4.
- H5 (anchor calibration): met; top-bin HC-BIC accuracy 0.960, non-decreasing: yes.
- S1 exposure-confounded networks: none.
- S8 arc_k1 - boot_upd > -0.02, random: mean +0.017 [+0.009, +0.025]; expectation met by the mean: yes; unadjusted signed-rank p = 1.91e-10.
- S8 arc_k1 - boot_upd > -0.02, reversed: mean +0.029 [+0.003, +0.054]; expectation met by the mean: yes; unadjusted signed-rank p = 0.000744.
- S8 arc_k1 - ARC(k=4) > -0.01, GPT: mean -0.024 [-0.033, -0.016]; expectation met by the mean: no; unadjusted signed-rank p = 0.126.
- S8 arc_k1 - ARC(k=4) > -0.03, rho=0: mean -0.010 [-0.016, -0.005]; expectation met by the mean: yes; unadjusted signed-rank p = 1.29e-11.
- S8 arc_k1 - ARC(k=4) > -0.03, rho=0.15: mean -0.015 [-0.023, -0.009]; expectation met by the mean: yes; unadjusted signed-rank p = 8.48e-08.

## 0. Completeness and consistency checks

| dataset | 250 | 500 | 1000 | 5000 | 10000 |
|---|---|---|---|---|---|
| hailfinder | 5 | 5 | 5 | 5 | 5 |
| hepar2 | 5 | 5 | 5 | 5 | 5 |
| water | 5 | 5 | 5 | 5 | 5 |
| win95pts | 5 | 5 | 5 | 5 | 5 |

- Networks in the results: hailfinder, hepar2, water, win95pts. Missing networks from the plan: none.
- Configurations: 100 present; 0 of the 100 planned configurations are missing.
- Base learners per configuration: min 3, max 3.
- ARC computed by heldout_eval.py and by heldout_posthoc.py (k = 4): 4500 matched runs, largest |F1 difference| = 0.00e+00.
- Data-only F1 in both files: largest difference = 0.00e+00.

## 1. Mean directed-edge F1 (all networks pooled)

Each cell averages every run: configuration x base learner (x corruption replicate). GPT = the five blind_full listings combined by mean rank.

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | 0.499 | 0.609 | 0.585 | 0.536 | 0.486 | 0.457 | 0.444 | 0.461 |
| boot_upd | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 |
| boot_only | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 |
| fixedw_0.8 | 0.483 | 0.595 | 0.580 | 0.539 | 0.472 | 0.413 | 0.368 | 0.141 |
| soft | 0.466 |  |  |  |  |  |  |  |
| conflict | 0.465 |  |  |  |  |  |  |  |
| hard_skeleton | 0.451 |  |  |  |  |  |  |  |
| legacy_soft_c0.75 |  | 0.620 | 0.590 | 0.534 | 0.446 | 0.363 | 0.306 | 0.000 |
| legacy_conflict_c0.55 |  | 0.494 | 0.489 | 0.478 | 0.460 | 0.444 | 0.437 | 0.378 |
| legacy_soft_c0.55 |  | 0.494 | 0.489 | 0.478 | 0.460 | 0.445 | 0.437 | 0.378 |
| arc_k2 | 0.486 | 0.602 | 0.575 | 0.524 | 0.481 | 0.453 | 0.444 | 0.457 |
| arc_k1 | 0.475 | 0.599 | 0.569 | 0.516 | 0.474 | 0.452 | 0.443 | 0.455 |
| data | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 |
| order edge accuracy | 0.749 | 1.000 | 0.958 | 0.869 | 0.721 | 0.588 | 0.495 | 0.000 |

Per network (ARC, boot_upd, Soft and data-only):

| dataset | method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|---|
| hailfinder | arc | 0.578 | 0.718 | 0.658 | 0.606 | 0.582 | 0.567 | 0.560 | 0.591 |
| hailfinder | boot_upd | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 |
| hailfinder | data | 0.540 | 0.540 | 0.540 | 0.540 | 0.540 | 0.540 | 0.540 | 0.540 |
| hailfinder | legacy_soft_c0.75 |  | 0.718 | 0.644 | 0.569 | 0.493 | 0.410 | 0.346 | 0.000 |
| hailfinder | soft | 0.572 |  |  |  |  |  |  |  |
| hepar2 | arc | 0.487 | 0.564 | 0.548 | 0.498 | 0.464 | 0.449 | 0.446 | 0.466 |
| hepar2 | boot_upd | 0.463 | 0.463 | 0.463 | 0.463 | 0.463 | 0.463 | 0.463 | 0.463 |
| hepar2 | data | 0.331 | 0.331 | 0.331 | 0.331 | 0.331 | 0.331 | 0.331 | 0.331 |
| hepar2 | legacy_soft_c0.75 |  | 0.565 | 0.549 | 0.480 | 0.398 | 0.325 | 0.286 | 0.000 |
| hepar2 | soft | 0.357 |  |  |  |  |  |  |  |
| water | arc | 0.380 | 0.470 | 0.469 | 0.412 | 0.332 | 0.284 | 0.251 | 0.112 |
| water | boot_upd | 0.173 | 0.173 | 0.173 | 0.173 | 0.173 | 0.173 | 0.173 | 0.173 |
| water | data | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 | 0.226 |
| water | legacy_soft_c0.75 |  | 0.510 | 0.510 | 0.471 | 0.368 | 0.309 | 0.256 | 0.000 |
| water | soft | 0.392 |  |  |  |  |  |  |  |
| win95pts | arc | 0.550 | 0.684 | 0.664 | 0.631 | 0.567 | 0.526 | 0.519 | 0.675 |
| win95pts | boot_upd | 0.525 | 0.525 | 0.525 | 0.525 | 0.525 | 0.525 | 0.525 | 0.525 |
| win95pts | data | 0.490 | 0.490 | 0.490 | 0.490 | 0.490 | 0.490 | 0.490 | 0.490 |
| win95pts | legacy_soft_c0.75 |  | 0.687 | 0.658 | 0.616 | 0.524 | 0.409 | 0.336 | 0.000 |
| win95pts | soft | 0.540 |  |  |  |  |  |  |  |

## 2. Confirmatory hypotheses (Section 6): one-sided Wilcoxon signed-rank tests, Holm correction over the 11 tests

Unit: configuration (network x sample size x seed); the difference is averaged over the three base learners and, for corrupted orders, the two replicates. Non-inferiority with margin m is tested as superiority of (difference + m). CI: 95% bootstrap interval of the mean difference, resampling configurations within each network (10,000 resamples, seed 0).

| test | comparison | level | margin | configs | mean_diff | ci_low | ci_high | p | p_holm | passed | mean_above_margin | nets_diff_pos | nets_above_margin | nets |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | arc - data | GPT | 0.000 | 100 | 0.102 | 0.086 | 0.118 | 2.75e-14 | 1.92e-13 | yes | yes | 4 | 4 | 4 |
| H1b | arc - boot_upd | GPT | 0.000 | 100 | 0.072 | 0.059 | 0.086 | 1.07e-12 | 6.45e-12 | yes | yes | 4 | 4 | 4 |
| H2 | arc - soft | GPT | -0.020 | 100 | 0.033 | 0.019 | 0.047 | 3.31e-09 | 9.92e-09 | yes | yes | 3 | 4 | 4 |
| H3a rho=0.75 | arc - legacy_soft_c0.75 | rho=0.75 | 0.000 | 100 | 0.093 | 0.078 | 0.109 | 1.48e-12 | 7.39e-12 | yes | yes | 3 | 3 | 4 |
| H3a random | arc - legacy_soft_c0.75 | random | 0.000 | 100 | 0.138 | 0.120 | 0.156 | 7.48e-15 | 5.99e-14 | yes | yes | 3 | 3 | 4 |
| H3a reversed | arc - legacy_soft_c0.75 | reversed | 0.000 | 100 | 0.461 | 0.418 | 0.502 | 8.55e-16 | 7.7e-15 | yes | yes | 4 | 4 | 4 |
| H3b rho=0.75 | arc - boot_upd | rho=0.75 | -0.050 | 100 | 0.030 | 0.021 | 0.039 | 2.3e-17 | 2.3e-16 | yes | yes | 3 | 4 | 4 |
| H3b random | arc - boot_upd | random | -0.050 | 100 | 0.018 | 0.009 | 0.026 | 4.52e-18 | 4.97e-17 | yes | yes | 2 | 4 | 4 |
| H3b reversed | arc - boot_upd | reversed | -0.050 | 100 | 0.035 | 0.014 | 0.054 | 1.58e-08 | 3.16e-08 | yes | yes | 3 | 3 | 4 |
| H4 rho=0 | arc - legacy_soft_c0.75 | rho=0 | -0.020 | 100 | -0.011 | -0.018 | -0.005 | 1.27e-10 | 5.06e-10 | yes | yes | 0 | 3 | 4 |
| H4 rho=0.15 | arc - legacy_soft_c0.75 | rho=0.15 | -0.020 | 100 | -0.006 | -0.014 | 0.001 | 2.12e-08 | 3.16e-08 | yes | yes | 2 | 3 | 4 |

Per-network mean differences:

| test | net_hailfinder | net_hepar2 | net_water | net_win95pts |
|---|---|---|---|---|
| H1a | 0.037 | 0.156 | 0.155 | 0.060 |
| H1b | 0.033 | 0.024 | 0.207 | 0.025 |
| H2 | 0.005 | 0.130 | -0.012 | 0.009 |
| H3a rho=0.75 | 0.157 | 0.124 | -0.025 | 0.117 |
| H3a random | 0.214 | 0.160 | -0.004 | 0.182 |
| H3a reversed | 0.591 | 0.466 | 0.112 | 0.675 |
| H3b rho=0.75 | 0.023 | -0.014 | 0.111 | 0.001 |
| H3b random | 0.015 | -0.017 | 0.078 | -0.006 |
| H3b reversed | 0.047 | 0.003 | -0.061 | 0.150 |
| H4 rho=0 | -0.000 | -0.001 | -0.041 | -0.003 |
| H4 rho=0.15 | 0.013 | -0.001 | -0.041 | 0.006 |

With the GPT prior, Soft, Conflict and Hard differ by at most 4.44e-01 in F1 on any run.
Passed after Holm correction: 11 of 11. No test failed.
The signed-rank test concerns the location of the paired differences, not their mean. For every test it agrees with the sign of (mean difference + margin).

Reported alongside H2 (descriptive, two-sided Wilcoxon, no correction):

| test | comparison | level | configs | mean_diff | ci_low | ci_high | p | nets_diff_pos | nets |
|---|---|---|---|---|---|---|---|---|---|
| H2 Hard | arc - hard_skeleton | GPT | 100 | 0.047 | 0.032 | 0.062 | 6.4e-06 | 3 | 4 |
| H2 Conflict | arc - conflict | GPT | 100 | 0.034 | 0.020 | 0.047 | 1.45e-05 | 3 | 4 |

## 3. H5: HC-BIC (anchor) calibration on the held-out runs

| bin | accuracy | votes |
|---|---|---|
| [0, 0.2] | 0.648 | 2224 |
| (0.2, 0.4] | 0.776 | 1011 |
| (0.4, 0.6] | 0.861 | 898 |
| (0.6, 0.8] | 0.909 | 799 |
| (0.8, 1] | 0.960 | 1038 |

- Non-decreasing across non-empty bins (tolerance 0.02): met.
- Top-bin accuracy 0.960 (criterion >= 0.85): met.
- H5 overall: met.

By network (descriptive):

| dataset | [0, 0.2] | (0.2, 0.4] | (0.4, 0.6] | (0.6, 0.8] | (0.8, 1] |
|---|---|---|---|---|---|
| hailfinder | 0.698 | 0.863 | 0.950 | 0.987 | 0.996 |
| hepar2 | 0.684 | 0.821 | 0.861 | 0.929 | 0.972 |
| water | 0.635 | 0.724 | 0.625 | 0.730 | 0.786 |
| win95pts | 0.591 | 0.735 | 0.853 | 0.871 | 0.924 |

By sample size (descriptive):

| n | [0, 0.2] | (0.2, 0.4] | (0.4, 0.6] | (0.6, 0.8] | (0.8, 1] |
|---|---|---|---|---|---|
| 250 | 0.601 | 0.762 | 0.839 | 0.955 | 0.962 |
| 500 | 0.659 | 0.749 | 0.870 | 0.947 | 0.963 |
| 1000 | 0.699 | 0.784 | 0.819 | 0.934 | 0.967 |
| 5000 | 0.616 | 0.774 | 0.912 | 0.892 | 0.962 |
| 10000 | 0.672 | 0.806 | 0.848 | 0.881 | 0.953 |

## 4. Secondary analyses (Section 7, descriptive)

### S1. Pretraining exposure (recognition probe) and prior quality

| network | recognized | benchmark_name | stated_confidence | recalled_edges | recall_precision | recall_coverage | named_correctly | exposure_confounded | acc_blind_full | listings_blind_full | acc_blind_names | listings_blind_names | acc_anon_full | listings_anon_full | acc_named_full | listings_named_full | consensus_acc_GPT | consensus_acc_gpt_names | consensus_acc_gpt_rankonly |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hailfinder | yes | Hurricane causal graph benchmark | 0.890 | 60 | 0.317 | 0.288 | no | no | 0.691 | 5 | 0.624 | 5 | 0.658 | 5 | 0.667 | 1 | 0.697 | 0.515 | 0.697 |
| hepar2 | yes | ALARM | 0.930 | 12 | 0.417 | 0.041 | no | no | 0.763 | 5 | 0.657 | 5 | 0.629 | 5 | 0.333 | 1 | 0.821 | 0.740 | 0.821 |
| water | no |  | 0.000 | 0 |  | 0.000 | no | no | 0.682 | 5 | 0.936 | 5 | 0.700 | 5 | 0.727 | 1 | 0.773 | 1.000 | 0.773 |
| win95pts | no |  | 0.000 | 0 |  | 0.000 | no | no | 0.682 | 5 | 0.661 | 5 | 0.666 | 5 | 0.679 | 1 | 0.705 | 0.705 | 0.705 |

- Exposure-confounded networks (named correctly, or at least 50% of true edges recalled): none. Their GPT-prior results are labeled as possibly helped by memory; the corrupted-order arm does not use the LLM.

### S2 and S3. Descriptions against names only; mean rank with and without pairwise support

| test | comparison | level | configs | mean_diff | ci_low | ci_high | p | nets_diff_pos | nets |
|---|---|---|---|---|---|---|---|---|---|
| S2: GPT (descriptions) - names only | arc (GPT) - arc (gpt_names) | GPT | 100 | -0.021 | -0.029 | -0.013 | 0.0224 | 2 | 4 |
| S3: GPT (with pairwise support) - rank only | arc (GPT) - arc (gpt_rankonly) | GPT | 100 | 0.016 | 0.012 | 0.022 | 3.14e-08 | 4 | 4 |
| ARC - data-only (gpt_names) | arc - data | gpt_names | 100 | 0.123 | 0.110 | 0.135 | 1.15e-17 | 4 | 4 |
| ARC - boot_upd (gpt_names) | arc - boot_upd | gpt_names | 100 | 0.093 | 0.082 | 0.104 | 6.02e-11 | 4 | 4 |
| ARC - data-only (gpt_rankonly) | arc - data | gpt_rankonly | 100 | 0.086 | 0.068 | 0.103 | 9e-12 | 4 | 4 |
| ARC - boot_upd (gpt_rankonly) | arc - boot_upd | gpt_rankonly | 100 | 0.056 | 0.040 | 0.071 | 0.000191 | 3 | 4 |

| method | GPT | gpt_names | gpt_rankonly |
|---|---|---|---|
| arc | 0.499 | 0.519 | 0.482 |
| boot_upd | 0.426 | 0.426 | 0.426 |
| soft | 0.466 | 0.479 |  |
| order edge accuracy | 0.749 | 0.740 | 0.749 |

### S4. Does the gate know the order's quality?

| evidence | runs | spearman_aL_vs_acc | mean_abs_aL_minus_acc |
|---|---|---|---|
| n_eff >= 4 | 3167 | 0.809 | 0.095 |
| n_eff < 4 (flagged) | 733 | 0.092 | 0.206 |

| level | runs|not flagged | runs|flagged | a_L|not flagged | a_L|flagged | order_acc|not flagged | order_acc|flagged | neff|not flagged | neff|flagged |
|---|---|---|---|---|---|---|---|---|
| GPT | 211 | 89 | 0.774 | 0.700 | 0.744 | 0.760 | 11.211 | 1.250 |
| rho=0 | 242 | 58 | 0.957 | 0.821 | 1.000 | 1.000 | 16.218 | 0.751 |
| rho=0.15 | 486 | 114 | 0.919 | 0.811 | 0.951 | 0.991 | 16.218 | 0.750 |
| rho=0.3 | 489 | 111 | 0.844 | 0.765 | 0.862 | 0.897 | 16.121 | 0.756 |
| rho=0.5 | 495 | 105 | 0.734 | 0.765 | 0.724 | 0.708 | 15.986 | 0.788 |
| rho=0.75 | 495 | 105 | 0.634 | 0.754 | 0.588 | 0.584 | 16.067 | 0.822 |
| random | 494 | 106 | 0.564 | 0.750 | 0.493 | 0.502 | 16.309 | 0.930 |
| reversed | 255 | 45 | 0.253 | 0.853 | 0.000 | 0.000 | 15.986 | 1.286 |

- Reversed orders: 15.0% of runs are flagged; they carry 33.8% of the total F1 loss of ARC against boot_upd. Flagged runs: ARC 0.004 vs boot_upd 0.110; not flagged: ARC 0.542 vs boot_upd 0.482.
- GPT prior: 29.7% of runs flagged; median n_eff 7.59.

### S5. Regret against the matched fixed-weight family (best member chosen after the fact)

| levels | method | max_regret | mean_regret | worst_level |
|---|---|---|---|---|
| corruption levels | arc_k4 | 0.013 | -0.001 | rho=0.3 |
| corruption levels | arc_k2 | 0.026 | 0.005 | rho=0.3 |
| corruption levels | arc_k1 | 0.034 | 0.009 | rho=0.3 |
| corruption levels | boot_upd | 0.190 | 0.084 | rho=0 |
| corruption levels | fixedL_0.5 | 0.190 | 0.084 | rho=0 |
| corruption levels | fixedL_0.55 | 0.123 | 0.056 | rho=0 |
| corruption levels | fixedL_0.6 | 0.088 | 0.044 | reversed |
| corruption levels | fixedL_0.65 | 0.126 | 0.037 | reversed |
| corruption levels | fixedL_0.7 | 0.166 | 0.037 | reversed |
| corruption levels | fixedL_0.75 | 0.201 | 0.041 | reversed |
| corruption levels | fixedL_0.8 | 0.238 | 0.047 | reversed |
| corruption levels | fixedL_0.85 | 0.277 | 0.056 | reversed |
| corruption levels | fixedL_0.9 | 0.315 | 0.065 | reversed |
| corruption levels | fixedL_0.95 | 0.366 | 0.080 | reversed |
| corruption levels and GPT | arc_k4 | 0.020 | 0.002 | GPT |
| corruption levels and GPT | arc_k2 | 0.033 | 0.009 | GPT |
| corruption levels and GPT | arc_k1 | 0.044 | 0.013 | GPT |
| corruption levels and GPT | boot_upd | 0.190 | 0.085 | rho=0 |
| corruption levels and GPT | fixedL_0.5 | 0.190 | 0.085 | rho=0 |
| corruption levels and GPT | fixedL_0.55 | 0.123 | 0.056 | rho=0 |
| corruption levels and GPT | fixedL_0.6 | 0.088 | 0.043 | reversed |
| corruption levels and GPT | fixedL_0.65 | 0.126 | 0.034 | reversed |
| corruption levels and GPT | fixedL_0.7 | 0.166 | 0.034 | reversed |
| corruption levels and GPT | fixedL_0.75 | 0.201 | 0.036 | reversed |
| corruption levels and GPT | fixedL_0.8 | 0.238 | 0.041 | reversed |
| corruption levels and GPT | fixedL_0.85 | 0.277 | 0.049 | reversed |
| corruption levels and GPT | fixedL_0.9 | 0.315 | 0.058 | reversed |
| corruption levels and GPT | fixedL_0.95 | 0.366 | 0.072 | reversed |

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| fixedL_0.5 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.427 | 0.426 |
| fixedL_0.55 | 0.464 | 0.493 | 0.489 | 0.478 | 0.461 | 0.445 | 0.434 | 0.376 |
| fixedL_0.6 | 0.482 | 0.530 | 0.524 | 0.506 | 0.477 | 0.451 | 0.434 | 0.338 |
| fixedL_0.65 | 0.502 | 0.559 | 0.552 | 0.527 | 0.490 | 0.454 | 0.431 | 0.300 |
| fixedL_0.7 | 0.510 | 0.578 | 0.569 | 0.540 | 0.493 | 0.449 | 0.420 | 0.260 |
| fixedL_0.75 | 0.516 | 0.590 | 0.579 | 0.546 | 0.493 | 0.444 | 0.408 | 0.225 |
| fixedL_0.8 | 0.519 | 0.599 | 0.587 | 0.549 | 0.490 | 0.434 | 0.394 | 0.188 |
| fixedL_0.85 | 0.517 | 0.606 | 0.592 | 0.550 | 0.483 | 0.422 | 0.378 | 0.150 |
| fixedL_0.9 | 0.512 | 0.612 | 0.595 | 0.550 | 0.476 | 0.409 | 0.361 | 0.111 |
| fixedL_0.95 | 0.505 | 0.617 | 0.596 | 0.545 | 0.465 | 0.390 | 0.339 | 0.061 |
| arc_k4 | 0.499 | 0.609 | 0.585 | 0.536 | 0.486 | 0.457 | 0.444 | 0.461 |
| arc_k2 | 0.486 | 0.602 | 0.575 | 0.524 | 0.481 | 0.453 | 0.444 | 0.457 |
| arc_k1 | 0.475 | 0.599 | 0.569 | 0.516 | 0.474 | 0.452 | 0.443 | 0.455 |
| boot_upd | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 |

### S6. Risk: runs below data-only

Share of runs more than 0.005 below data-only (soft* and conflict*: stated confidence with the GPT prior; c = 0.75 and c = 0.55 with corrupted orders):

| m | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | 0.213 | 0.010 | 0.040 | 0.092 | 0.227 | 0.292 | 0.360 | 0.293 |
| arc_k2 | 0.233 | 0.020 | 0.058 | 0.122 | 0.237 | 0.302 | 0.357 | 0.303 |
| arc_k1 | 0.273 | 0.020 | 0.063 | 0.130 | 0.240 | 0.303 | 0.357 | 0.307 |
| boot_upd | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 |
| boot_only | 0.587 | 0.587 | 0.587 | 0.587 | 0.587 | 0.587 | 0.587 | 0.587 |
| fixedw_0.8 | 0.290 | 0.000 | 0.008 | 0.092 | 0.305 | 0.512 | 0.620 | 0.920 |
| soft* | 0.070 | 0.000 | 0.032 | 0.125 | 0.400 | 0.603 | 0.700 | 0.960 |
| conflict* | 0.070 | 0.000 | 0.003 | 0.013 | 0.018 | 0.027 | 0.045 | 0.597 |

10th percentile of (method - data-only):

| m | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | -0.048 | 0.089 | 0.062 | 0.000 | -0.056 | -0.086 | -0.099 | -0.257 |
| arc_k2 | -0.076 | 0.085 | 0.050 | -0.016 | -0.059 | -0.091 | -0.104 | -0.275 |
| arc_k1 | -0.091 | 0.085 | 0.040 | -0.027 | -0.069 | -0.092 | -0.101 | -0.278 |
| boot_upd | -0.139 | -0.139 | -0.139 | -0.139 | -0.139 | -0.139 | -0.139 | -0.139 |
| boot_only | -0.172 | -0.172 | -0.172 | -0.172 | -0.172 | -0.172 | -0.172 | -0.172 |
| fixedw_0.8 | -0.066 | 0.063 | 0.049 | -0.002 | -0.069 | -0.136 | -0.185 | -0.443 |
| soft* | 0.000 | 0.099 | 0.058 | -0.031 | -0.119 | -0.236 | -0.311 | -0.697 |
| conflict* | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.048 |

### S7. PC calibration and the estimated a_PC

| bin | accuracy | votes |
|---|---|---|
| [0, 0.2] | 0.338 | 1564 |
| (0.2, 0.4] | 0.297 | 853 |
| (0.4, 0.6] | 0.277 | 658 |
| (0.6, 0.8] | 0.237 | 683 |
| (0.8, 1] | 0.096 | 1124 |

| estimate | runs | mean_estimate | mean_true | mean_overestimate | share_overestimated | spearman |
|---|---|---|---|---|---|---|
| a_PC estimated by ARC (GPT prior) | 300 | 0.608 | 0.244 | 0.364 | 0.920 | 0.884 |
| a_PC estimated from the data sources only | 300 | 0.652 | 0.244 | 0.408 | 0.993 | 0.910 |

| dataset | a_PC_ARC | a_PC_data | true_PC_accuracy |
|---|---|---|---|
| hailfinder | 0.513 | 0.514 | 0.014 |
| hepar2 | 0.500 | 0.505 | 0.028 |
| water | 0.677 | 0.763 | 0.256 |
| win95pts | 0.740 | 0.824 | 0.677 |

## 5. Amendment 1, S8: smaller shrinkage strength (descriptive; no Holm correction)

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc_k4 | 0.499 | 0.609 | 0.585 | 0.536 | 0.486 | 0.457 | 0.444 | 0.461 |
| arc_k2 | 0.486 | 0.602 | 0.575 | 0.524 | 0.481 | 0.453 | 0.444 | 0.457 |
| arc_k1 | 0.475 | 0.599 | 0.569 | 0.516 | 0.474 | 0.452 | 0.443 | 0.455 |
| boot_upd | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 | 0.426 |
| data | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 |

| test | configs | mean_diff | ci_low | ci_high | p | expectation_met_by_mean | test_passed_unadjusted | nets_above_margin | nets |
|---|---|---|---|---|---|---|---|---|---|
| arc_k1 - boot_upd > -0.02, random | 100 | 0.017 | 0.009 | 0.025 | 1.91e-10 | yes | yes | 4 | 4 |
| arc_k1 - boot_upd > -0.02, reversed | 100 | 0.029 | 0.003 | 0.054 | 0.000744 | yes | yes | 3 | 4 |
| arc_k1 - ARC(k=4) > -0.01, GPT | 100 | -0.024 | -0.033 | -0.016 | 0.126 | no | no | 2 | 4 |
| arc_k1 - ARC(k=4) > -0.03, rho=0 | 100 | -0.010 | -0.016 | -0.005 | 1.29e-11 | yes | yes | 3 | 4 |
| arc_k1 - ARC(k=4) > -0.03, rho=0.15 | 100 | -0.015 | -0.023 | -0.009 | 8.48e-08 | yes | yes | 3 | 4 |
| arc_k2 - boot_upd > -0.02, random | 100 | 0.017 | 0.009 | 0.025 | 8.38e-11 | yes | yes | 4 | 4 |
| arc_k2 - boot_upd > -0.02, reversed | 100 | 0.030 | 0.006 | 0.054 | 0.000386 | yes | yes | 3 | 4 |
| arc_k2 - ARC(k=4) > -0.01, GPT | 100 | -0.012 | -0.019 | -0.007 | 0.00061 | no | yes | 3 | 4 |
| arc_k2 - ARC(k=4) > -0.03, rho=0 | 100 | -0.007 | -0.013 | -0.003 | 3.11e-16 | yes | yes | 4 | 4 |
| arc_k2 - ARC(k=4) > -0.03, rho=0.15 | 100 | -0.010 | -0.016 | -0.005 | 1.68e-12 | yes | yes | 4 | 4 |

The expectations of Amendment 1 were written for k = 1; the k = 2 rows are reported for completeness.

## 6. Exploratory variants (Section 8; not used to change ARC or to support any claim)

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | 0.499 | 0.609 | 0.585 | 0.536 | 0.486 | 0.457 | 0.444 | 0.461 |
| arc_guard1 | 0.461 | 0.583 | 0.555 | 0.510 | 0.463 | 0.440 | 0.433 | 0.469 |
| arc_guard1.645 | 0.460 | 0.578 | 0.547 | 0.505 | 0.457 | 0.436 | 0.431 | 0.470 |
| arc_guard1.96 | 0.459 | 0.577 | 0.546 | 0.502 | 0.455 | 0.435 | 0.432 | 0.472 |
| arc_a0L_0.5 | 0.435 | 0.537 | 0.512 | 0.481 | 0.457 | 0.439 | 0.438 | 0.537 |
| fixedL_estPC | 0.519 | 0.605 | 0.589 | 0.549 | 0.490 | 0.434 | 0.394 | 0.184 |
| softboot_c0.55 | 0.465 | 0.517 | 0.510 | 0.490 | 0.456 | 0.424 | 0.408 | 0.299 |
| softboot_c0.75 | 0.485 | 0.620 | 0.590 | 0.534 | 0.446 | 0.363 | 0.306 | 0.000 |
| boot_only | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 | 0.376 |
| fixedw_0.55 | 0.416 | 0.445 | 0.441 | 0.429 | 0.412 | 0.395 | 0.385 | 0.327 |
| fixedw_0.6 | 0.435 | 0.485 | 0.478 | 0.459 | 0.430 | 0.402 | 0.385 | 0.287 |
| fixedw_0.65 | 0.454 | 0.522 | 0.514 | 0.488 | 0.447 | 0.409 | 0.384 | 0.247 |
| fixedw_0.7 | 0.467 | 0.552 | 0.542 | 0.509 | 0.459 | 0.413 | 0.381 | 0.211 |
| fixedw_0.75 | 0.476 | 0.574 | 0.562 | 0.524 | 0.466 | 0.414 | 0.376 | 0.177 |
| fixedw_0.8 | 0.483 | 0.595 | 0.580 | 0.539 | 0.472 | 0.413 | 0.368 | 0.141 |
| fixedw_0.85 | 0.484 | 0.605 | 0.588 | 0.542 | 0.470 | 0.404 | 0.358 | 0.112 |
| fixedw_0.9 | 0.486 | 0.611 | 0.592 | 0.543 | 0.465 | 0.393 | 0.344 | 0.078 |
| fixedw_0.95 | 0.485 | 0.617 | 0.594 | 0.540 | 0.456 | 0.378 | 0.324 | 0.031 |

## 7. Secondary outcomes: SHD and orientation accuracy (mean over runs)

shd:

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | 60.99 | 53.59 | 55.28 | 58.52 | 61.91 | 63.87 | 64.50 | 61.37 |
| boot_upd | 64.17 | 64.17 | 64.17 | 64.17 | 64.17 | 64.17 | 64.17 | 64.17 |
| arc_k1 | 62.19 | 54.02 | 55.99 | 59.49 | 62.46 | 64.04 | 64.57 | 61.88 |
| legacy_soft_c0.75 |  | 53.06 | 55.21 | 59.44 | 65.97 | 72.49 | 76.77 | 99.92 |
| soft | 65.01 |  |  |  |  |  |  |  |
| data | 66.69 | 66.69 | 66.69 | 66.69 | 66.69 | 66.69 | 66.69 | 66.69 |

orient_acc:

| method | GPT | rho=0 | rho=0.15 | rho=0.3 | rho=0.5 | rho=0.75 | random | reversed |
|---|---|---|---|---|---|---|---|---|
| arc | 0.845 | 0.986 | 0.953 | 0.877 | 0.798 | 0.750 | 0.732 | 0.686 |
| boot_upd | 0.746 | 0.746 | 0.746 | 0.746 | 0.746 | 0.746 | 0.746 | 0.746 |
| arc_k1 | 0.795 | 0.967 | 0.925 | 0.834 | 0.775 | 0.742 | 0.727 | 0.671 |
| legacy_soft_c0.75 |  | 1.000 | 0.957 | 0.865 | 0.718 | 0.586 | 0.494 | 0.000 |
| soft | 0.739 |  |  |  |  |  |  |  |
| data | 0.728 | 0.728 | 0.728 | 0.728 | 0.728 | 0.728 | 0.728 | 0.728 |

