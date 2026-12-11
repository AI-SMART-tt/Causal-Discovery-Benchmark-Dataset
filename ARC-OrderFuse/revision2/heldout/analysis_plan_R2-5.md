# R2-5 held-out evaluation: pre-specified analysis plan

（中文说明：这是留出评测的预设分析计划，在任何留出结果出来之前写定。它规定检验哪些假设、用什么统计方法、什么算通过或不通过。结果回来后严格按此执行，无论结果好坏都如实报告。正文和回复信可以引用这份计划，证明我们没有看结果再调整。）

- Written: 2026-12-05, about 15:30 UTC. At this time the learners were still running on the authors' computer. No held-out prior, probe answer, vote or F1 value had been seen.
- Status: frozen. Any later change will be added as a dated amendment at the end of this file. The original text will not be edited.

## 1. Purpose

Reviewer 2 (comment 5) noted that the same benchmark was used to develop and to evaluate the gate, and that the LLM may have seen the benchmark graphs during pretraining. This evaluation tests the gate on networks that played no part in its development. All settings stay as they were. A second arm controls for pretraining exposure by building the order from the ground truth and corrupting it, so that the LLM's memory plays no role.

## 2. Networks

Four discrete Bayesian networks from the bnlearn repository. None was used at any stage of method development, tuning or the evaluation in the manuscript.

| Network | Nodes | Arcs |
|---|---|---|
| hepar2 | 70 | 123 |
| win95pts | 76 | 112 |
| hailfinder | 56 | 66 |
| water | 32 | 66 |

Variable descriptions come only from the authors' own Hugin `label` fields in the `.net` files. Where a node has no label, the prompt carries the variable name and its states, as in the published protocol. If a network cannot be downloaded or fails to run, it is reported as missing. It is not replaced.

## 3. Frozen components

Nothing below is changed after results are seen.

- Code: the released ARC-OrderFuse package, copied unchanged into the work folder. SHA-256 of the files used:
  - `src/arcfuse.py` 2045e65fc5cda98919e6ccba226ad50465b7f21261f27d9696d49ac47f90f5ef
  - `src/evaluate_grid.py` 2f100ca8bf90e021fd6ecae207037d320c398de089f211e3b4aede0883e63230
  - `src/prior.py` d97d0aad169375e7e467e41361c7c51f7c17528e6d591cdb08934b68f50461af
  - `src/run_grid.py` 39e190ef7aa2186f53b6276a08a4cdebe59c8787d3edc08fa073b3620571d8ac
  - `src/baseline.py` 59be93fa1918aa2712a01b319d3fcce62f8c7954ebe5db3d751c5442795a34fb
  - `scripts/elicit_priors.py` 90b88d77988930c99bd3d7a0c2b4100c6372414576c943ec4f8b7ec8bdd02f7e
  - `scripts/prepare_heldout.py` 2eae06103e99cb884e3df94c2002dd34b43f42f9774d6fd6571ed293cb548e81
  - `scripts/heldout_eval.py` 2884281496aef8405a43956d3a419712aca3829b41835009d64a77c0a5e33849
- ARC: a0_L = 0.8, a0_PC = 0.75, k = 4, T = 8, a_max = 0.98, δ = 0.05, B = 20 bootstrap resamples, HC-BIC as the fixed anchor.
- Base learners: PC (α = 0.05, maximum conditioning set 2), GES, HC-BIC (at most 3 parents, 100 iterations).
- Fixed rules: η = 0.62, λ = 0.7, λ_conf = 0.35, τ = 0.35.
- Data grid: the `main` variant of `run_grid.py`, which gives the same sample sizes and seeds as the main study. PYTHONHASHSEED = 0.
- LLM prior: gpt-5.4-mini with the same prompts as the main study (the prompt hash is logged for every call). Five `blind_full` listings combined by mean rank are the primary prior. Five `blind_names` listings, five `anon_full` listings, one `named_full` call and one recognition probe are also collected.
- Corrupted orders: ρ ∈ {0, 0.15, 0.3, 0.5, 0.75, 1.0 (random), reversed}. Two replicates for 0 < ρ ≤ 1 and stated confidence 0.75. The seeds use the same `stable_int` rule as the main study.

Reduced grid, decided before the run: if the projected runtime is above about 10 hours, n = 10000 is dropped first, then the slowest network. Any reduction is reported.

## 4. Outcome and unit of analysis

- Primary outcome: directed-edge F1, as in the manuscript. SHD and orientation accuracy are secondary.
- Unit: a configuration is one network × sample size × seed. Each configuration gives three runs, one per base learner. For tests, the paired difference between two methods is averaged over the three base learners, so each configuration gives one difference.
- Four networks are too few for tests at the network level. Per-network means and the number of networks that show the same sign are reported as descriptive results.

## 5. Methods compared

- Computed on the computer by `heldout_eval.py`: data-only, ARC, bootstrap fusion without the order with a_PC fixed at 0.75 (`boot_only`), fixed log-odds weights for the order, soft and conflict fusion with bootstrap evidence, the legacy Hard, Soft and Conflict rules, and the exploratory variants listed in Section 8.
- Computed afterwards from the saved runs, with the same code as the main-study analysis:
  - `boot_upd`: the same bootstrap evidence without the order, with a_PC estimated from the data sources. This is ARC's own data channel and the strongest order-free control in the main study.
  - Matched fixed-weight family: a_L fixed at 0.5, 0.55, …, 0.95, with a_PC estimated exactly as in `boot_upd`. Only the rule for the order weight differs from ARC.
  - HC-BIC and PC vote calibration, the evidence measure n_eff, and the estimated a_L against the true order accuracy.

## 6. Confirmatory hypotheses

Each test is one-sided, at α = 0.05, using the Wilcoxon signed-rank test on configuration-level differences. Non-inferiority with margin m is tested as superiority of (difference + m). Holm's correction is applied across all eleven tests below. Every result also gets a two-sided 95% bootstrap interval, resampling configurations within each network (10,000 resamples, seed 0).

- **H1. Gain with the real LLM prior** (GPT `blind_full`)
  - H1a: ARC > data-only.
  - H1b: ARC > `boot_upd`.
- **H2. No loss against the fixed rules with the real prior:** ARC − Soft > −0.02, with Soft at the prior's own stated confidence. Hard and Conflict are reported alongside.
- **H3. Robustness under badly corrupted orders.** For each ρ ∈ {0.75, random, reversed}:
  - H3a: ARC > Soft with c = 0.75. At c = 0.75, Hard, Soft and Conflict give identical outputs.
  - H3b: ARC − `boot_upd` > −0.05 (non-inferiority, margin 0.05).
- **H4. No loss under accurate orders.** For ρ ∈ {0, 0.15}: ARC − Soft with c = 0.75 > −0.02.
- **H5. Anchor calibration** (descriptive criterion, not part of the Holm family). On the held-out runs, HC-BIC vote accuracy does not decrease across the five stability bins (|x| in [0, 0.2], (0.2, 0.4], (0.4, 0.6], (0.6, 0.8], (0.8, 1]), with a tolerance of 0.02. In the top bin it is at least 0.85.

Counting H1a, H1b, H2, 3 × H3a, 3 × H3b and 2 × H4 gives eleven tests.

## 7. Secondary analyses

These are descriptive and are reported in full.

- **S1. Pretraining exposure.** For each network the probe reports whether it is recognized, the name given, and the precision and coverage of the recalled edges. A network is called exposure-confounded when the probe names it correctly or recalls at least 50% of its true edges. For such networks the result with the GPT prior is labeled as possibly helped by memory. The corrupted-order arm does not depend on the LLM, so it remains the clean test for those networks.
- **S2. Descriptions vs names only:** `gpt_names` against `gpt`.
- **S3. Prior representation:** mean-rank order only (`gpt_rankonly`) against mean rank with pairwise support (`gpt`).
- **S4. Whether the gate knows the order's quality:** Spearman correlation between the estimated a_L and the edge-level order accuracy, split by n_eff ≥ 4 and n_eff < 4. Also the share of the reversed-order loss against `boot_upd` that falls in runs with n_eff < 4.
- **S5. Regret:** for each corruption level, the gap between ARC and the best member of the matched fixed-weight family, chosen after the fact. Maximum and mean over levels, for ARC and for each fixed weight.
- **S6. Risk:** share of runs below data-only by more than 0.005, and the 10th percentile of (method − data-only), for each method and level.
- **S7. PC calibration and the estimated a_PC against PC's true orientation accuracy**, the same analysis as in the main study.

## 8. Exploratory variants

These are not used to change ARC or to support any claim about it.

- `arc_guard` (z = 1, 1.645, 1.96): the order is muted when its unshrunk agreement is not distinguishable from 1/2.
- `arc_a0L_0.5`: a neutral prior for the order reliability.
- `fixedL_estPC`: fixed a_L = 0.8 with ARC's joint estimate of a_PC.
- `softboot_c0.55` and `softboot_c0.75`: convex fusion with bootstrap evidence.

## 9. Reporting commitments

- Every hypothesis in Section 6 is reported in the response letter and the supplement, whether it passes or fails, with the exact numbers.
- If a test fails, the manuscript's claims are narrowed to match. The method is not changed.
- Missing networks, reduced grids, failed API calls and any other departure from this plan are listed.
- The held-out runs, priors (including raw LLM responses), per-run results and the analysis scripts go into the reproducibility package.

## Amendments

### Amendment 1 (2026-12-05 15:58 UTC; no held-out prior, vote or F1 had been seen)

This adds one secondary analysis. The primary analysis of the frozen default (Sections 3–6) is unchanged.

- **S8. Smaller shrinkage strength.** ARC with k = 1 and with k = 2, everything else frozen. On the development benchmark, k sets how much agreement evidence the data must supply before the order's reliability moves away from its prior. Smaller k gave higher F1 under reversed orders but lower F1 under accurate orders and under a weakened anchor.
- **Expectations, written down before the held-out results:**
  - Under random and reversed orders, ARC(k = 1) − `boot_upd` > −0.02.
  - With the GPT prior, ARC(k = 1) − ARC(k = 4) > −0.01.
  - Under accurate orders (ρ ≤ 0.15), ARC(k = 1) falls below ARC(k = 4) by at most 0.03.
- **Reporting:**
  - The same configuration-level Wilcoxon tests and bootstrap intervals as in Section 6 are reported, without Holm correction, as descriptive results.
  - These results are not used to change the default.

### Amendment 2 (2026-12-05 16:09 UTC; no held-out prior, probe answer, vote or F1 had been seen)

This fixes implementation details that Sections 4–8 left open. No hypothesis, margin, test or criterion changes.

- **Analysis code, written and frozen now:**
  - `heldout_posthoc.py` (SHA-256 88c09200c87c607205c23a7073b922a4162a7e9dab46f18566dcf5943aed1876) computes the quantities of Section 5 and S8 from the saved runs. It builds the prior settings and corrupted orders exactly as `heldout_eval.py` does and imports its fusion code.
  - `heldout_analysis.py` (SHA-256 ed6fcb7b13b274693361733228fedf620b08c71bc73642f986e6b5180770ef10) runs every test and table of this plan and writes the report.
  - Both were run end to end on a subset of the development benchmark (4 graphs, 36 configurations) only to check that they work. Those numbers are not results of this evaluation.
- **Replicates.** For corrupted orders with two replicates, the configuration-level difference averages over the three base learners and the two replicates.
- **Signed-rank test.** `scipy.stats.wilcoxon` (scipy 1.18.1) with `alternative='greater'` and default settings: zero differences are dropped, and the normal approximation is used above 50 configurations. The test concerns the location of the paired differences, not their mean. The report therefore also gives the mean difference with its bootstrap interval, and flags any test where the two disagree.
- **Holm.** Step-down adjusted p-values over the 11 tests. A hypothesis passes when its adjusted p is below 0.05.
- **Bootstrap.** Within each network, configurations are resampled with replacement, keeping the network's count. The statistic is the pooled mean difference. Percentile interval; `numpy.random.default_rng(0)`.
- **H5.** Votes equal to zero carry no direction and are excluded, as in the main study. A bin with no votes is skipped in the monotonicity check. If the top bin has no votes, H5 is reported as not met.
- **S1.** "Names it correctly" means the benchmark name returned by the probe, lowercased with only letters and digits kept, contains: "hepar" (hepar2); "win95" or "windows95" (win95pts); "hailfinder" (hailfinder); "water" (water).
- **S4.** Runs (configuration × base learner × replicate) with the GPT prior and all corrupted orders. a_L and n_eff come from ARC with k = 4.
- **S5.** Mean F1 over runs at each level. Regret is reported over the seven corruption levels (as planned) and, as in the main-study table, with the GPT level added.
- **S6.** "Soft" is Soft at the prior's stated confidence for the GPT prior and Soft with c = 0.75 for corrupted orders. "Conflict" is Conflict at the stated confidence and with c = 0.55, respectively.
- **S7.** True PC accuracy is the vote-weighted share of correct PC directions on candidate pairs that are true edges, the main-study definition.
- **S8.** Each expectation is checked in two ways: by the mean difference, and by the one-sided signed-rank test on (difference + margin), unadjusted.
