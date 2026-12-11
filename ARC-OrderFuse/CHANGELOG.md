# Changes

## Second revision (December 2026)

Compared with the public commit eec5297 of the repository:

- **Self-contained folder.** eec5297 contained only `src/`, `scripts/`, `priors/blind/` and `requirements.txt` of this folder. The dataset index was at `metadata/dataset_index.csv` in the repository root, but the code reads `ARC-OrderFuse/data/dataset_index.csv`. This folder now holds everything the code reads:
  - `data/` (graphs, `dataset_index.csv`, variable descriptions);
  - `runs/` (base-learner outputs and bootstrap counts for all 885 data configurations);
  - `results/` (per-run results and all summary tables);
  - `priors/submitted/`;
  - every analysis and figure script.
- **Method code unchanged.** `src/` contains the same code as eec5297; only comments were removed. The files with comments, byte-identical to eec5297, are kept in `revision2/heldout/work/src/`.
- **README.md** gives step-by-step commands. It also maps every table and figure to the file that produces it.
- **`requirements.txt`** pins the versions that produced `results/`. The learner versions moved to `requirements-rerun.txt`.
- **New `scripts/verify_release.py`** compares the rebuilt outputs with `results/`, file by file.
- **`ARC_RESULTS` environment variable.** The table scripts read the per-run results from the folder it names. This lets the whole pipeline run on recomputed results; the default is `results`.
- **`scripts/elicit_priors.py --summary-only`** rebuilds `blind_prior_summary.csv` from the cached responses, without API calls.
- **`scripts/explain_run.py`** now ends its summary with an evidence check. It reports whether the data gave the order more weight than its prior (n_eff ≥ k). A new option `--k` sets the shrinkage strength for sensitivity analysis; without it, ARC runs with the default k = 4 as before.
- **Removed `results/tables/blind_prior_by_dataset.csv`.** It was an earlier version of `T16_prior_protocols_by_dataset.csv`, and no script produced it.
- **New `revision2/`** holds every analysis added in the second revision, with its scripts, cached inputs and the held-out benchmark (`revision2/heldout/`).
  `revision2/figures/` draws Figs. A1–A3.
