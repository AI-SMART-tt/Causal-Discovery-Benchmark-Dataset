# Analyses added in the second revision

Every analysis below reuses the cached runs in `../runs/`. None of them refits a learner, except the optional `splitboot.py`, whose outputs are cached in `splitruns/`. Use the environment of `../requirements.txt` and `PYTHONHASHSEED=0`, and run all commands from the `ARC-OrderFuse` folder.

## 1. Per-run experiments

Each command writes one CSV to `output/revision2/`. Runtimes are for 4 cores.

| Command | Reviewer comment | What it computes |
|---|---|---|
| `python revision2/r2exp.py runs/main output/revision2/main.csv 4` | R2-1, R2-2, R2-6 | ARC, bootstrap votes without the order, fixed log-odds weights, soft fusion with bootstrap evidence, and the legacy rules at c = 0.55 and 0.75. Covers the GPT prior and every corrupted order. |
| `python revision2/r3exp.py corr output/revision2/corr.csv` | R2-3 | Corrupted orders in the three data settings. Anchor stress test: a share of the strongest HC-BIC votes is flipped. |
| `python revision2/r3exp.py votes output/revision2/votes.csv` | R2-3, R2-4 | PC, HC-BIC and LLM votes on every true edge, for calibration and error correlation |
| `python revision2/decor.py output/revision2/decor_split.csv 4` | R2-4 | Reliability estimate without shared-data sources. Votes from shared, independent and split bootstrap samples (`splitruns/`). |
| `python revision2/r4exp.py output/revision2/r4.csv` | R2-1, R2-2, R2-4, R2-6 | Strongest order-free controls, one-at-a-time hyperparameters, other order-error mechanisms, injected shared PC/HC errors, evidence (n_eff) |
| `python revision2/r5exp.py output/revision2/r5.csv` | R2-2 | Fixed order weight a_L = 0.5–0.95 with ARC's own data channel, and ARC over a0_L × k |
| `python revision2/r6exp.py output/revision2/r6.csv` | R2-4 | ARC with oracle reliabilities, computed from the true graph, as upper bounds |
| `python revision2/r6b.py output/revision2/r6b.csv` | R2-4 | Oracle a_PC that cannot flip PC. ARC with a signed a_PC. |
| `python revision2/r7exp.py output/revision2/r7.csv` | R2-2 | Shrinkage strength k = 4 (default), 2 and 1 on every evidence set: GPT prior, the other LLM priors, corrupted orders in the three data settings, other error mechanisms and anchor stress |

Optional, slow, needs `../requirements-rerun.txt`: `python revision2/splitboot.py lg 4` and `python revision2/splitboot.py bn 4` refit the bootstrap with independent resample indices and with disjoint halves of the data. They recreate `splitruns/` (Mildew is excluded: about 23 hours for PC alone).

## 2. Tables and figures

Each script reads the CSVs above from `output/revision2/`, prints its tables and writes its outputs there. Run them in this order:

```
python revision2/analyze.py
python revision2/analyze2.py
python revision2/analyze3.py
python revision2/analyze4.py
python revision2/analyze_split.py
python revision2/analyze5.py
python revision2/analyze6.py
python revision2/analyze7.py
python revision2/analyze8.py
python revision2/tables_r2.py
python revision2/real_priors_summary.py
python revision2/fig.py
python revision2/fig2.py
python revision2/fig3.py
```

| Script | Content |
|---|---|
| `analyze.py`, `analyze2.py` | Data fusion against gate suppression; factorial of evidence and rule; regret against fixed weights; risk below data-only (R2-1, R2-2, R2-6) |
| `analyze3.py`, `analyze4.py` | HC-BIC and PC vote calibration by data setting and sample size; corrupted orders and anchor stress in the three settings (R2-3) |
| `analyze_split.py` | Error correlation and gate behaviour with shared, independent and split bootstrap samples (R2-4) |
| `analyze5.py`, `analyze6.py` | Order-free controls, hyperparameters, error mechanisms, injected shared errors, evidence flag (R2-1, R2-2, R2-4, R2-6) |
| `analyze7.py` | Results by graph size, sample size, learner and family; risk; estimated against true order reliability (R2-6) |
| `analyze8.py` | Shrinkage strength k: mean F1 and paired comparisons for every evidence set (R2-2; sensitivity analysis, see also `heldout/`, analysis S8) |
| `tables_r2.py` | `S1`–`S4` summary tables and the regret of every rule (`S4b_regret.csv`) |
| `real_priors_summary.py` | Real LLM priors: how often each rule falls below data-only learning over the 160 prior–dataset combinations, and the Spearman correlation between prior accuracy and the gain of ARC over soft fusion (Section 5.6) |
| `fig.py`, `fig2.py`, `fig3.py` | Trade-off figure, anchor calibration and stress figure, reliability calibration and trade-off figure |

## 3. Appendix figures

These scripts draw Figs. A1–A3 and write them to `output/figures/`. Fig. A1 needs `output/revision2/r5.csv` from `r5exp.py`; Fig. A3 reads the released held-out report tables.

```
python revision2/figures/figA1.py
python revision2/figures/calib_rows.py
python revision2/figures/figA2.py
python revision2/figures/figA3.py
```

| Script | Content |
|---|---|
| `figures/figA1.py` | Fig. A1: regret of the matched fixed-weight rules and ARC |
| `figures/calib_rows.py` | HC-BIC and PC votes on true adjacencies of the PC candidate skeleton, in the four data-generating settings (`output/revision2/calib_rows.csv.gz`) |
| `figures/figA2.py` | Fig. A2: calibration of the HC-BIC anchor |
| `figures/figA3.py` | Fig. A3: pre-registered confirmatory tests on the held-out networks |
| `figures/style.py` | Shared plotting style |

## 4. Held-out benchmark (R2-5)

`heldout/` holds the evaluation on four bnlearn networks that were never used during development, with every setting frozen. It contains:

- the scripts;
- the analysis plan, written before any result was seen (`analysis_plan_R2-5.md`);
- the downloaded networks, the LLM responses, the cached runs and the per-run results.

See `heldout/README.md`.
