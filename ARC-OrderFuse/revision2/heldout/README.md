# Held-out benchmark

ARC-OrderFuse is evaluated, with every setting frozen, on four bnlearn networks that played no part in its development, tuning or earlier evaluation.

| Network | Nodes | Arcs |
|---|---|---|
| hepar2 | 70 | 123 |
| win95pts | 76 | 112 |
| hailfinder | 56 | 66 |
| water | 32 | 66 |

The analysis plan, `analysis_plan_R2-5.md`, was written and frozen before any held-out prior, vote or F1 value was seen. Its two amendments are dated and were also added before any result was seen:

- Amendment 1 adds a secondary analysis of smaller shrinkage strengths (k = 1 and k = 2).
- Amendment 2 fixes implementation details and the SHA-256 of the two analysis scripts.

The plan lists the SHA-256 of every script and source file used. Every hypothesis is reported, whether it passed or not, in `output/R2-5_report.md`, which opens with a summary. All eleven confirmatory tests passed after Holm correction.

## Contents

| Path | Content |
|---|---|
| `analysis_plan_R2-5.md` | Pre-specified hypotheses, tests, margins and secondary analyses |
| `scripts/prepare_heldout.py` | Builds the work folder: a frozen copy of `src/` and `scripts/`, and the downloaded networks |
| `scripts/heldout_eval.py` | Data-only, ARC, the fixed rules, the controls and the corrupted orders, from the cached runs |
| `scripts/heldout_posthoc.py` | `boot_upd`, the matched fixed-weight family, k = 1 and k = 2, true PC and order accuracy, votes on true edges |
| `scripts/heldout_analysis.py` | Every test and table of the plan; writes `output/R2-5_report.md` and one CSV per table |
| `work/data/` | The four networks: edges, CPTs and the original `.net` files |
| `work/priors/blind/` | Every GPT response with its prompt hash and raw answer (68 calls) |
| `work/runs/main/` | Learner outputs and bootstrap counts for the 100 configurations. `work/runs/run_config.json` records the versions |
| `work/src/`, `work/scripts/` | The frozen copy of the code used for the run, including `heldout_eval.py`, `heldout_posthoc.py` and `heldout_analysis.py`. Their SHA-256 values match those in the plan. The files in `../../src/` and `scripts/` contain the same code without comments |
| `work/results_heldout.csv.gz` | Per-run results written by `heldout_eval.py` on the authors' computer |
| `work/heldout_report.json` | Network sizes and the number of nodes with an author label |
| `work/elicit_log1.txt`, `work/grid_log1.txt` | Logs of the LLM calls and of the learner runs |
| `work/requirements.txt` | The requirements file used on the authors' computer |
| `output/` | `posthoc_runs.csv` and `posthoc_votes.csv` from `heldout_posthoc.py`; `R2-5_report.md` and tables `T0`–`T12` from `heldout_analysis.py` |

## How the results were produced

- **LLM calls, learners and `heldout_eval.py`:** on the authors' Windows computer on 5 December 2026, with Python 3.12.7, numpy 1.26.4, scipy 1.13.1, causal-learn 0.1.4.8 and `PYTHONHASHSEED=0`.
  - All 68 LLM calls succeeded.
  - The 100 learner tasks took 127.6 minutes with 31 workers, and none failed.
  - No network was missing and the grid was not reduced.
- **`heldout_posthoc.py` and `heldout_analysis.py`:** on Linux with Python 3.13.18, numpy 2.5.3, pandas 3.0.5 and scipy 1.18.1. `heldout_analysis.py` gives the same report with Python 3.12.3.
- **Cross-platform check:** `heldout_eval.py`, rerun on Linux, reproduces 97,499 of the 97,500 rows of `work/results_heldout.csv.gz` exactly.
  - The one exception is the exploratory variant `arc_a0L_0.5` for win95pts, n = 10000, seed 3, GES. Its F1 is 0.658 on Windows and 0.667 on Linux.
  - The reliabilities in that run differ by at most 4e-16 between the two platforms, which flips one tie.
  - No method used in a confirmatory test is affected. Python 3.12 and 3.13 on Linux give identical rows.
- **Row order:** the per-run CSV files are written by parallel workers, so their row order can change from run to run. The values do not. Because sums then run in a different order, a few means in the table CSVs can differ in the 17th significant digit; `R2-5_report.md` is identical. We checked this by running the commands below from a fresh copy of this folder.
- **Edits after the run:** in `work/grid_log1.txt`, the absolute path of the work folder on the authors' computer was replaced by `<work folder>`. For the release, comments were removed from the code in `../../src/` and `scripts/`; the code itself is unchanged. The files as run, with the SHA-256 values listed in the plan, are kept in `work/src/` and `work/scripts/`, except `prepare_heldout.py`, which only builds the work folder and is released without comments in `scripts/`. No other file was edited.

## Reproduce the analysis from the cached runs

Use the environment of `../../requirements.txt` and set `PYTHONHASHSEED=0` first, as in the main README. Then run from this folder (`revision2/heldout`):

```
cd work
python ../scripts/heldout_eval.py . results_heldout.csv 4
python ../scripts/heldout_posthoc.py . ../output/posthoc 4
cd ..
python scripts/heldout_analysis.py work work/results_heldout.csv output/posthoc output
```

To analyse the per-run results computed on the authors' computer, use `work/results_heldout.csv.gz` in place of `work/results_heldout.csv` in the last command. The released `output/` was produced this way.

## Rerun from scratch

These steps download the networks, query the LLM and refit the learners. Use the environment of `../../requirements-rerun.txt`. They write to a new folder, `rerun/`, so the released `work/` stays as it is.

1. Build the work folder:

   ```
   python scripts/prepare_heldout.py --release ../.. --download-script ../../../generators/download_public_datasets.py --out rerun
   ```

   Variable descriptions come only from the network authors' own `label` fields in the `.net` files. Where a node has none, the prompt carries the variable name and its states, as in the main study. None of the four networks has such labels.

2. Query the LLM. This needs `OPENAI_API_KEY` in the environment and makes 68 calls: per network, five `blind_full`, five `blind_names`, five `anon_full`, one `named_full` and one recognition probe. LLM answers are not deterministic, so new priors will differ from those in `work/priors/blind/`.

   ```
   cd rerun
   python scripts/elicit_priors.py --models gpt
   ```

3. Fit the learners and the bootstrap refits on the main-study grid (n = 250, 500, 1000, 5000, 10000; seeds 0–4; B = 20):

   ```
   python src/run_grid.py --variants main --workers 8
   ```

4. Run the commands of the previous section, with `rerun` in place of `work`.
