# ARC-OrderFuse

Code, cached learner outputs, LLM responses and per-run results of the ARC-OrderFuse experiments.

This folder is self-contained: reproducing the released results reads no file outside it. Only a rerun of the held-out evaluation from scratch uses the download script of the repository to fetch the networks again (`revision2/heldout/README.md`).

## Contents

| Path | Content |
|---|---|
| `src/arcfuse.py` | ARC (bootstrap votes, reliability estimation, log-odds fusion, abstention, acyclic projection) and the comparison rules |
| `src/prior.py` | Consensus of the LLM orders and pairwise LLM votes |
| `src/baseline.py`, `src/strong_baselines.py` | Base learners (PC, GES, HC-BIC), data generation, metrics, mature-library baselines |
| `src/run_grid.py` | Base learners, bootstrap refits and order-constrained searches for every data configuration |
| `src/evaluate_grid.py` | All fusion rules, controls and ablations, evaluated from the cached runs |
| `scripts/` | Prior elicitation, additional experiments, tables, figures, `explain_run.py` and `verify_release.py` |
| `data/` | Benchmark graphs, `dataset_index.csv`, variable descriptions (`data_dictionary.json`) |
| `priors/blind/` | 458 LLM responses (prompt, raw response, model, timestamp, prompt hash) |
| `priors/submitted/` | Priors of the earlier prompt protocol |
| `runs/` | Base-learner outputs and bootstrap counts for 885 data configurations: `main` (445), `tanh_laplace` (220), `lin_laplace` (220) |
| `results/` | Per-run results (`results_*.csv`), outputs of the slow jobs (`extras/`, `strong_baselines/`) and all summary tables (`tables/`) |

## Requirements

The analysis and the learners were run with different library versions, so there are two requirement files.

| Purpose | File | Python | Pinned versions |
|---|---|---|---|
| Rebuild results, tables and figures from the cached runs (Sections 1 and 2) | `requirements.txt` | 3.12 or 3.13 | numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2 |
| Rerun the learners, bootstrap refits and baselines (Section 5) | `requirements-rerun.txt` | 3.12.7 | numpy 1.26.4, scipy 1.13.1, causal-learn 0.1.4.8 |

With other SciPy versions, the Wilcoxon p-values in `T9_paired_tests.csv` and `T9b_paired_tests_full.csv` can differ in the fourth decimal. All other outputs are unaffected.

## 1. Rebuild every result from the cached runs

This takes about 3 minutes on 4 cores. It needs no API key and no learner run.

Set up, on Linux or macOS:

```
cd ARC-OrderFuse
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONHASHSEED=0 ARC_RESULTS=output/results
```

Set up, on Windows PowerShell:

```
cd ARC-OrderFuse
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONHASHSEED = "0"; $env:ARC_RESULTS = "output/results"
```

Then run:

```
python src/evaluate_grid.py --out output/results --workers 4
python scripts/make_tables.py output/results output/tables
python scripts/calibration.py runs priors/blind output/tables
python scripts/rank_tables.py output/results output/tables
python scripts/conf_sensitivity.py runs priors/blind . output/tables/T3c_fixed_rules_stated_confidence.csv
python scripts/elicit_priors.py --summary-only
python scripts/analysis/gate_response.py
python scripts/analysis/paired_tests.py
python scripts/analysis/dataset_tables.py
python scripts/analysis/three_settings_summary.py
python scripts/analysis/knowledge_interfaces.py
python scripts/analysis/interfaces_by_provider.py
python scripts/analysis/conflict_resolution.py
python scripts/analysis/vote_strength.py priors/blind
python scripts/analysis/hc_vote_calibration_by_sem.py
python scripts/vstructure_diag.py
python scripts/gen_tex_tables.py
python scripts/make_figs.py output/tables output/figures
python scripts/fig_dataset.py output/tables/T5d_dataset_level_fixed_rules.csv output/figures
python scripts/fig_atlas.py output/tables/T5d_dataset_level_fixed_rules.csv data output/figures
python scripts/fig_corruption.py output/tables output/figures
python scripts/fig_error_decomposition.py output/results/results_main.csv output/figures
python scripts/fig_prompt_protocols.py output/tables/T16_prior_protocols_by_dataset.csv priors/blind output/figures
python scripts/fig_strong_baselines.py output/tables/T21d_strong_baselines_three_settings_final.csv output/tables/T21e_order_guided_three_settings.csv output/figures
python scripts/verify_release.py
```

- The first command recomputes every fusion rule, control and ablation from `runs/` and writes the per-run results to `output/results/`.
- `ARC_RESULTS=output/results` makes every later script read these recomputed results instead of the released copies. Only the outputs of the slow jobs in Section 5 (`results/extras/`, `results/strong_baselines/`) are read from the release.
- The last command compares every file in `output/` with the released copy in `results/`. It should end with:

```
34 released files: 34 identical, 0 within 1e-09, 0 different, 0 not recomputed
```

LaTeX table bodies are written to `output/latex/`, figures to `output/figures/`, and the numbers quoted in the text to `output/tables/numbers_for_text.json`.

## 2. Inspect the gate decisions of one run

```
python scripts/explain_run.py --dataset alarm --n 1000 --seed 0 --learner pc_cl
```

The script first prints the estimated reliabilities (a_L, a_PC) and the amount of data evidence behind them (n_eff). It also prints how many conflicts were won by the order or by the data, and how many orientations were abstained or reversed to keep the graph acyclic.

An evidence check follows. When n_eff for the order is below the shrinkage strength k = 4, the data gave the order less weight than its prior, so the order was not verified by the data. In that case the output mainly reflects the prior.

**Shrinkage strength.** `--k` sets the shrinkage strength of the reliability estimates (in code, `arcfuse.arc_orient(..., k=...)`); the default is k = 4. Other values are offered for sensitivity analysis; their results on the development benchmark are in `revision2/` (`r7exp.py`, `analyze8.py`) and on the held-out networks in `revision2/heldout/`.

It then writes one row per candidate adjacency to `output/tables/explain_<dataset>_n<n>_seed<seed>_<learner>.csv`. Each row has:

- the true edge and the base learner's edge;
- the PC, HC-BIC and LLM votes and their log-odds contributions;
- the fused probability;
- whether the sources conflict;
- the final decision, and whether it was reversed for acyclicity.

Any cached run can be inspected:

| Option | Values |
|---|---|
| `--dataset` | any dataset in `data/dataset_index.csv` |
| `--n` | BNLearn: 250, 500, 1000, 5000, 10000. LLM-Graphs: 250, 500, 1000, 5000. |
| `--seed` | 0–4 |
| `--learner` | `pc_cl`, `ges_cl`, `hc_bic_lite` |
| `--variant` | `main`, `tanh_laplace`, `lin_laplace` |
| `--k` | shrinkage strength: 4 (default); other values for sensitivity analysis |

## 3. Per-run result files

| File | Rows | One row per |
|---|---|---|
| `results_main.csv` | 99,120 | variant × dataset × n × seed × base learner × method × prior |
| `results_corruption.csv` | 224,280 | the same, for corrupted orders (columns `rho`, `rep`) |
| `results_priors.csv` | 82,305 | the same, for other LLM providers and prompt protocols |

**Methods:**
- `data`: base learner alone.
- `hard`, `soft`, `conflict`: fixed rules.
- `arc`: ARC.
- `arc_*`: ablations and sensitivity settings of ARC.
- `oracle`, `random`, `wrong`: true, random and reversed orders.
- `order_on_cpdag`, `mec_consistent`: class-preserving rules.

**Metrics:** `f1` (directed-edge F1), `precision`, `recall`, `shd`, `skeleton_f1`, `orient_f1`, `reversed`, `dtop_rate`.

**Gate audit columns:**
- `rel_llm`, `rel_pc`: estimated reliabilities.
- `neff_llm`, `neff_pc`: evidence behind them.
- `conflicts`, `llm_wins`, `data_wins`, `abstain`, `cycle_avoids`.

## 4. Where each table and figure comes from

Numbering follows the revised manuscript.

| Table or figure | Generated file(s) in `output/` |
|---|---|
| Table 6 | `latex/oracle_summary.tex` |
| Table 7 | `latex/main_results.tex` |
| Table 8 | `tables/T9b_paired_tests_full.csv`, `latex/paired_evidence.tex` |
| Table 9 | `latex/providers.tex` |
| Tables 10–12 | `tables/T5d_dataset_level_fixed_rules.csv`, `latex/dataset_effects.tex`, `latex/weak_cases.tex` |
| Table 13 | `latex/sample_size.tex` |
| Table 14 | `tables/T2_structural_profile.csv`, `latex/structural.tex`. DtopRate is the mean of `dtop_rate` in `results_main.csv`. |
| Table 15 | `figures/fig_prior_corruption_data.csv`, `tables/T3_corruption_sweep.csv`, `latex/corruption.tex`. The column "Order-free" is the method `boot_upd` of `output/revision2/r4.csv` (see below). |
| Table 16 | `latex/prompt_protocols.tex`, `latex/probe_strata.tex`, `tables/T16_prior_protocols_by_dataset.csv` |
| Table 17 | `tables/T21d_strong_baselines_three_settings_final.csv`, `tables/T21e_order_guided_three_settings.csv` |
| Table 18 | `latex/runtime.tex` |
| Table A2 | `tables/T4_ablation_sensitivity.csv` and `tables/T3_corruption_sweep.csv` (random and reversed orders), `latex/ablation.tex`, `latex/sensitivity.tex`. Rows added in the second revision: see below. |
| Table A3 | `tables/T20_rank_diagnostic.csv` |
| Table A4 | `tables/T11_gate_audit.csv`, `latex/gate_audit.tex` |
| Figures 2–8 | `figures/fig_main_comparison`, `fig_rank_diagnostic`, `fig_dataset_atlas`, `fig_method_delta_heatmap`, `fig_failure_modes`, `fig_sample_size`, `fig_gate_audit` (`.pdf`/`.png`) |
| Figures 9–13 | `figures/figure_error_decomposition_panel`, `fig_prior_corruption`, `fig_prompt_protocol_heatmap`, `fig_prompt_robustness`, `figure_strong_baselines_panel` |

The analyses added in the second revision are in `revision2/` (see `revision2/README.md`). Their per-run files are written to `output/revision2/`, and the appendix figures to `output/figures/`.

| Table, figure or section | Script(s) |
|---|---|
| Table 15, column "Order-free"; Table A2, row "Order-free control, a_PC estimated" | `revision2/r4exp.py`, then `revision2/analyze5.py` (method `boot_upd`) |
| Table A2, rows "Consensus order instead of pairwise order votes" and "Fixed-soft fusion on bootstrap votes" | `revision2/r2exp.py`, then `revision2/tables_r2.py` (`S1`, `S2`; methods `arc` with prior `gpt_rankonly`, and `softboot_c0.75`) |
| Fig. A1 | `revision2/r5exp.py`, then `revision2/tables_r2.py` (`S4`, `S4b_regret.csv`) and `revision2/figures/figA1.py` |
| Fig. A2 | `revision2/figures/calib_rows.py`, then `revision2/figures/figA2.py` |
| Fig. A3 | `revision2/figures/figA3.py`, from `revision2/heldout/output/T2_confirmatory.csv` |
| Section 4.5, estimated HC-BIC reliability | Table A2 (row "HC-BIC reliability estimated (no anchor)") |
| Section 5.6, 160 combinations of a real prior and a dataset | `revision2/tables_r2.py` (`S3`), then `revision2/real_priors_summary.py` |
| Section 5.7, dependence between the sources | `revision2/r3exp.py votes` and `revision2/decor.py`, then `revision2/analyze_split.py`; injected shared errors: `revision2/r4exp.py`, then `revision2/analyze6.py`; realized PC accuracy: `revision2/r6exp.py`, `revision2/r6b.py` |
| Section 5.8, order-free control, fixed weights, risk and graph size | `revision2/r2exp.py`, `r4exp.py`, `r5exp.py`, then `revision2/analyze.py`, `analyze2.py`, `analyze5.py`–`analyze7.py` |
| Section 5.8, linear Laplace setting and anchor calibration | `revision2/r3exp.py corr`, then `revision2/analyze3.py`, `analyze4.py` |
| Section 5.9 and Fig. A3 | `revision2/heldout/` (report `output/R2-5_report.md`, tables `T0`–`T12`) |

## 5. Rerun from scratch

```
pip install -r requirements-rerun.txt
python scripts/elicit_priors.py
python src/run_grid.py --workers 8
python scripts/run_extras.py --job lingam
python scripts/run_extras.py --job softprior
python scripts/edge_recovery.py output/extras/edge_recovery.csv
python scripts/bic_diag.py output/extras/bic_diag.csv 250,500,1000,5000,10000
python scripts/run_strong_baselines.py --workers 8
```

- `elicit_priors.py` reads `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` and `GEMINI_API_KEY` from the environment. It skips responses that already exist in `priors/blind/`.
- `run_grid.py` skips configurations that already exist in `runs/`. Delete them to recompute.
- A full rerun of the learners and bootstrap refits takes about 32 hours on one machine.
- PC and HC-BIC outputs may differ slightly across library versions. The cached outputs in `runs/` reproduce the reported numbers exactly.
