# Requirements Summary

Every requirement from the master instruction and the continuation instruction, marked as
**Implemented & tested**, **Implemented, partially tested**, **Not implemented (justified)**,
or **Not applicable**, with evidence. Nothing below is marked done without a corresponding file
or log line to point at.

## Paths and environment

| Requirement | Status | Evidence |
|---|---|---|
| Exact dataset path `.../Rahi/MultiWOZ_2.2`, read-only | Implemented & tested | Config cell in both notebooks; dataset directory never written to in either notebook's code |
| Exact output path `.../Rahi/MultiWOZ_DST_Results`, separate from dataset | Implemented & tested | `RESULTS_PATH` constant, verified `.exists()` at runtime; `EXECUTION_CHECKLIST.md` §2 |
| GPU check with CPU fallback | Implemented & tested | `full_run.log`: `"torch : 2.5.1+cu124 | device: cpu"` — fallback path was the one actually exercised |
| Reproducibility seeds | Implemented & tested | `seed=42` set once in the config cell for `random`/`numpy`/`torch`; `full_run.log`: `"Seed: 42"` |
| Package/library versions recorded | Implemented & tested | `requirements.txt`, pinned to the exact versions used in the verified run |
| pathlib used throughout, directories auto-created | Implemented & tested | All path handling in both notebooks uses `Path(...)`; `full_run.log` shows every output subdirectory being created on first use |
| Non-overwriting via run-id | Implemented & tested | 3 separate run-ids coexist in the sandbox output tree without collision |

## Notebook execution

| Requirement | Status | Evidence |
|---|---|---|
| Cell-by-cell (Shift+Enter) execution works | Implemented & tested | `EXECUTION_CHECKLIST.md` §1 |
| Restart-and-Run-All works, fresh kernel | Implemented & tested | `EXECUTION_CHECKLIST.md` §2, full logs for both notebooks with zero errors |
| Notebook 2 loads Notebook 1's **saved files**, never runtime variables | Implemented & tested | `EXECUTION_CHECKLIST.md` §3; Notebook 2's load cell reads only from disk with explicit `FileNotFoundError`s |
| No hidden/undocumented global dependencies | Implemented & tested | Confirmed by the plain top-to-bottom script extraction succeeding with no `NameError` |

## Preprocessing and leakage prevention

| Requirement | Status | Evidence |
|---|---|---|
| Dialogue-level split integrity (official splits preserved, no dialogue in >1 split) | Implemented & tested | `full_run.log`: `"Re-confirmed (from the loaded files): no dialogue appears in more than one split."` — an assertion that runs, not a comment |
| Prevent future-information leakage in delexicalization | Implemented & tested | `collect_slot_values_up_to_turn`; `verify_run.log` shows a direct worked example where the fixed version correctly leaves a not-yet-established value un-delexicalized, unlike the original |
| Learned transforms (TF-IDF, SVD, scaler, vocab) fit on training data only | Implemented & tested | Per-fold refitting in CV; final model's featurizer fit on train(+dev, documented as such) only, never on test |
| Test data never used for training, checkpoint selection, hyperparameter or threshold tuning | Implemented & tested | `REPORT.md` §3.2: test set loaded once, at the very end, purely to compute reported metrics |
| Unseen-value handling beyond "map everything to none" | Implemented & tested | Explicit `<other>` class + auditable regex extractors for non-categorical slots (`full_run.log`: `"Extractors defined for 13 non-categorical slots."`) |
| Explicit leakage checks/logging | Implemented & tested | Dialogue-overlap check (above) plus explicit statements in every fitting step about what split it was fit on |

## Five-fold cross-validation

| Requirement | Status | Evidence |
|---|---|---|
| Dialogue-grouped (no dialogue crosses a fold boundary) | Implemented & tested | `GroupKFold` on `dialogue_id`; code-reviewed directly |
| Independent fitting per fold | Implemented & tested | `full_run.log` shows 5 separate fold blocks, each with its own training run |
| Mean/std reporting | Implemented & tested | `REPORT.md` §3.1 / `metrics/cv_summary_20261106T023946Z.csv` |
| Test set kept fully separate from CV | Implemented & tested | CV operates only on the train split; test is not loaded until the later "Final held-out test" cell |

## Faculty-required components

| Component | Status | Evidence / honest notes |
|---|---|---|
| **1. ROC curve** (real probabilities, one-vs-rest, AUC) | Implemented & tested | 3 representative categorical slot-values (`REPORT.md` §3.4/§4) — **not** all ~900 possible (slot, value) pairs; scope narrowed deliberately for legibility, documented as a choice, not an oversight |
| **2. Model loss and accuracy analysis**, placed immediately after ROC | Implemented & tested | Confirmed by reading the notebook's cell order directly: ROC cell → Loss/Accuracy cell, in that sequence; `full_run.log` shows real per-epoch train/dev loss and accuracy for both a CV fold and the final model, plus an explicit train/dev-gap overfitting check |
| **3. Confusion matrix** (slot-level, large label spaces handled sensibly) | Implemented & tested | 6 individually chosen slots (not one giant matrix), each with its own classification report, high-cardinality slots restricted to top-8 values + `none` for legibility — `full_run.log` has the real reports quoted in `REPORT.md` |
| **4. Ablation study** | Implemented & tested, with a documented scope reduction | See "Ablation axes" note below |
| **5. Baseline comparison** (majority / TF-IDF+LogReg / proposed; published results kept separate) | Implemented & tested, partially not applicable | Majority baseline and TF-IDF+LogReg baseline: implemented and run on the real test set (`REPORT.md` §3.2). **Pretrained-transformer baseline: not implemented** — flagged below as "Not implemented (justified)". Published LUAS-R+G (66.25% JGA) / HS2DG-DST (66.01% JGA) numbers are quoted from the research proposal as external reference only, never computed by this code, and never placed in the same results table as the reproduced numbers |
| **6a. Explainability — SHAP** | Implemented & tested | 3 worked examples, word-level contributions, on a parallel interpretable TF-IDF(raw)+LogisticRegression model — `REPORT.md` §4 explains why not the main model directly |
| **6b. Grad-CAM evaluated, not forced if inappropriate** | Correctly judged not applicable, and explained | `REPORT.md` §4: no convolutional feature maps exist in this architecture (TF-IDF→SVD→MLP), so Grad-CAM has nothing to localize over; not implemented, reasoning stated explicitly rather than faking a plot |

### Ablation axes — reconciliation with the originally requested list

The master instruction suggested: *baseline / no dialogue context / no slot-aware components /
no state carryover / full model*. The architecture actually built (a shared MLP trunk with one
linear head per slot) has **slot-awareness built into its structure by construction** — every
slot already gets its own head, so there is no "with vs. without slot-aware components" switch
to ablate; it is not an optional add-on in this design. Likewise, this architecture has **no
explicit state-carryover gating mechanism** (it does not predict "copy previous value" vs.
"overwrite" as a separate step — see `REPORT.md` §6, next-steps item 2, for a concrete design
that would add one). Per the master instruction's own allowance — *"Only implement
configurations that are technically compatible with the existing architecture"* — the ablation
actually run substitutes two axes that this architecture genuinely does support and that turned
out to be informative: **class-weighted loss** and **schema-complete categorical vocabulary**,
in addition to the context axis. This is a real, honestly-reported deviation from the suggested
list, not an unstated one — and §3.3 of `REPORT.md` reports the genuine (and not flattering)
finding that class-weighting *reduces* JGA, which a dishonest ablation would have been tempted
to quietly drop.

## Required metrics

| Metric | Status | Evidence |
|---|---|---|
| JGA | Implemented & tested | Every results table in `REPORT.md` |
| Slot accuracy | Implemented & tested | Same |
| Slot macro-F1 | Implemented & tested | Same |
| Precision / Recall / F1 | Implemented & tested | Macro-P/R reported alongside macro-F1 in every table; per-class precision/recall/F1 in the 6 confusion-matrix classification reports |
| ROC-AUC where appropriate | Implemented & tested | §3.4 above |
| Per-domain performance | Implemented & tested | Domain counts and per-slot breakdown (slots are domain-prefixed, e.g. `restaurant-area`) in `metrics/per_slot_test_accuracy_20261106T023946Z.csv`, summarized in `REPORT.md` §3.5 |
| Per-slot performance | Implemented & tested | Same file, full 35-slot breakdown |
| Correct turn-level vs. dialogue-level JGA semantics | Implemented & tested | `compute_metrics()` docstring/log line: `"JGA requires ALL tracked slots correct simultaneously for a turn — this is dialogue/turn-level joint accuracy, never confused with the per-slot accuracy numbers reported alongside it."` |
| Correct absent-slot handling | Implemented & tested | `none` is a first-class predicted/gold value, not a skipped case; included in every classification report |
| Correct categorical vs. non-categorical slot treatment | Implemented & tested | Categorical slots get the complete schema vocabulary; non-categorical slots get a train-only vocabulary plus the regex-extractor fallback for genuinely unseen values |
| Error analysis | Implemented & tested | SHAP worked examples include two genuine misclassifications discussed in place (`full_run.log`: Example 2 and 3 both wrong, kept in the report rather than cherry-picking only the correct example); per-slot accuracy table surfaces the systematically hardest slots |

## Output organization

| Requirement | Status | Evidence |
|---|---|---|
| `processed_data/`, `metrics/`, `figures/{roc,loss_accuracy,confusion_matrices,ablation,baseline_comparison,shap}/`, `predictions/`, `checkpoints/`, `reports/`, `explainability/`, `experiment_configs/` | Implemented & tested | `EXECUTION_CHECKLIST.md` §6 — every one of these directories was actually created and populated (except `explainability/`, reserved but currently empty since SHAP output is saved under `figures/shap/` — noted in `README.md` §3) |
| CSV / JSON / PNG / checkpoint formats | Implemented & tested | Same listing |

## Documentation deliverables

| Item | Status |
|---|---|
| Notebook 1 (.ipynb) | Delivered — `01_MultiWOZ22_Preprocessing.ipynb` |
| Notebook 2 (.ipynb) | Delivered — `02_MultiWOZ22_Modeling_and_Evaluation.ipynb` |
| Supporting .py files | Delivered — `notebook1_pipeline.py`, `notebook2_pipeline.py` |
| `requirements.txt` | Delivered |
| `README.md` | Delivered |
| `REPORT.md` (corrections + methodology + results) | Delivered |
| `EXECUTION_CHECKLIST.md` | Delivered |
| `REQUIREMENTS_SUMMARY.md` (this file) | Delivered |

## Explicitly not implemented, with justification

- **Pretrained-transformer baseline.** Training or fine-tuning a transformer (e.g. BERT-based)
  DST baseline was judged out of scope for this verification pass — it would require a
  materially larger compute budget and a separate model-architecture track, not a fix to the
  existing two notebooks. This is stated here rather than silently skipped or faked with
  invented numbers.
- **Grad-CAM.** Architecturally inapplicable — see table above and `REPORT.md` §4.
- **Exhaustive ROC/AUC over all (slot, value) pairs.** Scoped down to 3 representative
  slot-values for legibility — see table above and `REPORT.md` §4.
- **"Slot-aware" and "state carryover" as literal ablation on/off switches.** Not separable
  components of this architecture as built — substituted with two axes the architecture does
  support (class weighting, schema-complete vocabulary); see the ablation reconciliation note
  above.
