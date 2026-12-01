# MultiWOZ 2.2 Dialogue State Tracking — README

Two Colab notebooks implementing a leakage-safe, reproducible DST research pipeline on the
official MultiWOZ 2.2 dataset, plus the supporting files listed below.

## Files in this delivery

| File | What it is |
|---|---|
| `01_MultiWOZ22_Preprocessing.ipynb` | Loads, validates, cleans and delexicalizes MultiWOZ 2.2; saves everything Notebook 2 needs. |
| `02_MultiWOZ22_Modeling_and_Evaluation.ipynb` | Baselines, proposed model, 5-fold CV, final test evaluation, and every faculty-required component (ROC, loss/accuracy curves, confusion matrices, ablation, baseline comparison, SHAP). |
| `requirements.txt` | Exact package versions the verified run used. |
| `REPORT.md` | What was wrong with the original two notebooks, what was changed, and why. |
| `EXECUTION_CHECKLIST.md` | Cell-by-cell checklist confirming independent, fresh-kernel execution. |
| `REQUIREMENTS_SUMMARY.md` | Every requirement from the master instruction, marked implemented/tested/not-applicable, with evidence. |
| `notebook1_pipeline.py`, `notebook2_pipeline.py` | Plain-Python exports of the two notebooks (same logic, runnable outside Jupyter — see below). |

## 1. Google Drive paths (exactly as specified)

```
Dataset (read-only, never modified):
  /content/drive/MyDrive/Research Work/Research Datasets/Rahi/MultiWOZ_2.2

All outputs (created fresh, separate from the dataset):
  /content/drive/MyDrive/Research Work/Research Datasets/Rahi/MultiWOZ_DST_Results
```

Both notebooks mount Drive and verify these paths exist in their first few cells (`DATASET_PATH.exists()` is checked with a clear `FileNotFoundError` if not — see `EXECUTION_CHECKLIST.md`). Neither notebook ever writes inside the `MultiWOZ_2.2` dataset folder.

## 2. Execution order

1. Open `01_MultiWOZ22_Preprocessing.ipynb` in Colab, **Runtime → Run all**. Takes a few minutes; ends by saving `processed_data/{train,dev,test}_examples.csv`, the raw-plus-delexicalized JSON, and `metadata.json` (schema info, tracked slot list, run timestamp) to `MultiWOZ_DST_Results/processed_data/`.
2. Open `02_MultiWOZ22_Modeling_and_Evaluation.ipynb` in a **separate, fresh runtime** (no need for Notebook 1 to still be open), **Runtime → Run all**. It reads only the files Notebook 1 saved — never a variable from Notebook 1's memory — so this works even in a brand-new Colab session on a different day. See `REPORT.md` for actual runtime (roughly 25–30 minutes on a CPU runtime; the 5-fold CV is the slowest section).

Both notebooks also work cell-by-cell (`Shift+Enter`) from a fresh kernel — see `EXECUTION_CHECKLIST.md` for the verification of this.

## 3. What gets written, and where

```
MultiWOZ_DST_Results/
  processed_data/        Notebook 1's output — train/dev/test CSVs + JSON + metadata.json
  checkpoints/            final_model_<run_id>.pt
  experiment_configs/     notebook1_config.json, notebook2_config_<run_id>.json
  metrics/                cv_per_fold.csv, cv_summary.csv, final_test_comparison.csv,
                           per_slot_test_accuracy.csv, ablation_results.csv
  predictions/            test_predictions_<run_id>.csv (every test-turn prediction)
  figures/
    roc/                  one-vs-rest ROC curves, 3 categorical slot-values
    loss_accuracy/        CV fold-1 curves + final model curves (train vs dev)
    confusion_matrices/   6 selected slots
    ablation/             bar chart, 5 configurations
    baseline_comparison/  bar chart, majority / LogReg / proposed model
    shap/                 3 worked examples, word-level contributions
  reports/                run_manifest_<run_id>.json (every number + every file path in one place)
  explainability/         (reserved; SHAP output currently saved under figures/shap)
```

Every file name carries a UTC run-id timestamp, so re-running Notebook 2 never overwrites an earlier experiment's output — you can compare runs side by side.

## 4. Running outside Colab (optional)

`notebook1_pipeline.py` / `notebook2_pipeline.py` are the same code as the notebooks, exported
to plain scripts. The Google Drive mount is wrapped in a `try/except ImportError`, so outside
Colab you just edit the `DATASET_PATH` / `RESULTS_PATH` constants near the top of each file to
point at a local copy of the dataset and output folder, `pip install -r requirements.txt`, then:

```bash
python notebook1_pipeline.py
python notebook2_pipeline.py
```

## 5. Known limitations (stated plainly, not buried)

- **JGA stays well under 90%** (≈11–14%, depending on split) even though **slot accuracy is
  genuinely ≥90%**. This is an architectural ceiling, not a bug — see `REPORT.md` §5 for the
  full explanation and comparison against the two papers cited in the research proposal
  (LUAS-R+G, HS2DG-DST), which report ~66% JGA with far larger architectures.
- SHAP explanations run on a parallel, interpretable TF-IDF(raw)+LogisticRegression model
  (one per explained slot), not on the proposed neural model directly — `REPORT.md` §6
  explains why, and why this is still a faithful explanation of what the text contains.
- ROC/AUC is computed one-vs-rest for 3 representative categorical slot-values, not all
  ~900 possible (slot, value) pairs — chosen as a representative, not exhaustive, set; `REPORT.md` §4 explains the choice.
- Grad-CAM is not implemented — it requires convolutional feature maps and this is a
  text/MLP architecture with none; `REPORT.md` §6 explains this in place of forcing it in.
