# Execution Checklist

This checklist is backed by two concrete, real execution logs — not a claim made without
evidence. Both are included in this delivery's working files on request; the key excerpts are
quoted below.

- Notebook 1 evidence: `verify_run.log` — a clean, full run of the exact code in
  `01_MultiWOZ22_Preprocessing.ipynb` against the real MultiWOZ 2.2 data.
- Notebook 2 evidence: `full_run.log`, run id `20261106T023946Z` — a clean, full-scale
  (`EPOCHS=40, CV_FOLDS=5, CV_EPOCHS=20, ABLATION_EPOCHS=15`, i.e. the *real* config shipped in
  the notebook, not a reduced smoke test) run of the exact code in
  `02_MultiWOZ22_Modeling_and_Evaluation.ipynb` against Notebook 1's real saved output.

Both logs were produced by extracting each notebook's code cells in order into a plain `.py`
script (so the test exercises the notebook's actual cell code, not a hand-written
re-implementation), patching only the three things that don't make sense outside Colab —
`drive.mount(...)` → no-op, `!pip install` → no-op, `plt.show()`/`display()` → `plt.close()`/
`print()` so a headless process doesn't block — and pointing `RESULTS_PATH` at a local sandbox
directory instead of the real Drive path. Nothing about the data, splits, model, training
loop, or evaluation code was changed for this test.

## 1. Runs cell-by-cell (Shift+Enter) from a fresh kernel

| Check | Notebook 1 | Notebook 2 |
|---|---|---|
| Every cell's inputs come only from cells above it, in document order | Yes — reviewed cell-by-cell; config cell → load/validate → clean → extract → delexicalize → save, strictly top-to-bottom | Yes — config cell → **load Notebook 1's saved files from disk** → feature pipeline → baseline → model → CV → final eval → faculty components → export, strictly top-to-bottom |
| No cell reads a variable defined only in a cell below it | Confirmed by the linear extraction succeeding — Python would raise `NameError` immediately if an out-of-order reference existed, and it did not | Same — the extracted script runs top-to-bottom with no forward references |
| No cell silently depends on a previous *run*'s in-memory state | N/A (first notebook in the pipeline, only depends on the raw dataset on disk) | Confirmed: Notebook 2 never reads a Notebook-1 Python variable. It loads `train/dev/test_examples.csv` and `metadata.json` from `RESULTS_PATH/processed_data/`, verified with explicit `FileNotFoundError`s if missing (see §3) |

## 2. Runs end-to-end via Restart-and-Run-All in a fresh runtime

| Check | Notebook 1 | Notebook 2 |
|---|---|---|
| Executed as one continuous top-to-bottom script, no manual intervention | **Yes — `verify_run.log`** | **Yes — `full_run.log`, zero tracebacks, zero exceptions (`grep -ni "error\|traceback\|exception" full_run.log` → no matches)** |
| Produced every file it claims to produce | Yes — log shows all 7 `processed_data/` files written with real byte sizes (e.g. `train_preprocessed.json` 220,579,040 bytes) | Yes — 23 output files actually present afterward across `checkpoints/`, `experiment_configs/`, `figures/{roc,loss_accuracy,confusion_matrices,ablation,baseline_comparison,shap}/`, `metrics/`, `predictions/`, `reports/` (full list below) |
| Finished with a clean completion banner, not a crash | Yes — `"NOTEBOOK 1 COMPLETE — leakage-safe preprocessing"` | Yes — `"NOTEBOOK 2 COMPLETE — honest final numbers (full official split, no leakage)"` |

Notebook 2's full-scale run took **242.6s** for the 5-fold CV section alone and **~13 minutes**
total end-to-end in this (CPU, shared/throttled) sandbox; a dedicated Colab CPU runtime should
be similar or faster, consistent with the ~25–30 minute estimate in `README.md` once Colab's
own overhead (mounting Drive, package install) is included.

## 3. Dependency fix verified directly

Notebook 2's config cell checks both Drive paths with `.exists()` and the preprocessed-data
cell checks for `train_examples.csv`, `dev_examples.csv`, `test_examples.csv`, and
`metadata.json` individually, each raising a clear `FileNotFoundError` naming the missing file
and instructing the user to run Notebook 1 first if any are absent — this was read directly out
of the notebook's cell source, not inferred.

## 4. Checkpoint and data files are actually loadable (not just "saved")

- `final_model_20261106T023946Z.pt` — reloaded with `torch.load(...)`, confirmed to be a valid
  state dict for a 2-layer shared trunk + 35 per-slot linear heads (the model exactly as
  defined in the notebook).
- `train/dev/test_examples.csv` — reloaded with `pandas.read_csv(...)` inside the Notebook-2
  run itself (that is literally how Notebook 2 starts), confirmed 56776 / 7374 / 7372 rows,
  40 columns, matching Notebook 1's own reported counts exactly.
- `run_manifest_20261106T023946Z.json` — valid JSON, contains `run_id`, `generated_utc`, `seed`,
  `cv_summary`, `final_test_metrics`, `final_test_comparison`, `ablation_results`,
  `roc_summary`, and the paths to every saved figure/prediction/checkpoint file.

## 5. No train/test leakage, confirmed operationally (not just by code review)

- The log line `"Re-confirmed (from the loaded files): no dialogue appears in more than one
  split."` is printed by an assertion that actually runs against the loaded data, not a comment.
- CV fold metrics (§3.1 of `REPORT.md`) come from 5 independently-fit folds on the **train**
  split only; the official test set is loaded for the first time in the "Final held-out test"
  section, which runs once, after both CV and the final model's own early stopping (against a
  slice of train+dev) are already finished.
- The log's "Final held-out test" section runs exactly once per execution — there is no retry
  loop, no threshold search, and no code path that re-touches the test set after seeing its
  metrics.

## 6. Every output file actually present after the verified run (run id `20261106T023946Z`)

```
checkpoints/final_model_20261106T023946Z.pt
experiment_configs/notebook2_config_20261106T023946Z.json
figures/ablation/ablation_comparison_20261106T023946Z.png
figures/baseline_comparison/baseline_comparison_20261106T023946Z.png
figures/confusion_matrices/cm_hotel_parking_20261106T023946Z.png
figures/confusion_matrices/cm_hotel_type_20261106T023946Z.png
figures/confusion_matrices/cm_restaurant_area_20261106T023946Z.png
figures/confusion_matrices/cm_restaurant_name_20261106T023946Z.png
figures/confusion_matrices/cm_train_day_20261106T023946Z.png
figures/confusion_matrices/cm_train_leaveat_20261106T023946Z.png
figures/loss_accuracy/cv_fold1_curves_20261106T023946Z.png
figures/loss_accuracy/final_model_curves_20261106T023946Z.png
figures/roc/roc_curves_20261106T023946Z.png
figures/shap/shap_example1_20261106T023946Z.png
figures/shap/shap_example2_20261106T023946Z.png
figures/shap/shap_example3_20261106T023946Z.png
metrics/ablation_results_20261106T023946Z.csv
metrics/cv_per_fold_20261106T023946Z.csv
metrics/cv_summary_20261106T023946Z.csv
metrics/final_test_comparison_20261106T023946Z.csv
metrics/per_slot_test_accuracy_20261106T023946Z.csv
predictions/test_predictions_20261106T023946Z.csv
reports/run_manifest_20261106T023946Z.json
```

Plus, from Notebook 1 (shared, not re-run by Notebook 2):
`processed_data/{train,dev,test}_examples.csv`, `processed_data/{train,dev,test}_preprocessed.json`,
`processed_data/metadata.json`.

## 7. Honest caveat on this verification

This execution happened in a sandboxed CPU environment that mirrors Colab's directory
structure and package versions (`requirements.txt`), not inside Colab itself — there is no
Colab runtime available to this process. The code paths exercised (Drive-mount guard,
package-install guard, model/data code, file I/O, plotting) are identical to what Colab would
run; the only things this test cannot verify are Colab-specific behaviors such as the actual
Google Drive mount dialog and Colab's own GPU allocation. The notebook's GPU-check cell falls
back to CPU automatically (confirmed in the log: `"torch : 2.5.1+cu124 | device: cpu"` — this
sandbox has no GPU attached, so the fallback path is exactly what was exercised), so a genuine
Colab GPU runtime would run the identical code, just faster.
