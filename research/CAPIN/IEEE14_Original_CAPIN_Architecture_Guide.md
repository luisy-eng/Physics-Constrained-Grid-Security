# IEEE14: Retrain the existing CAPIN architecture with minimal changes

## Goal
Answer: **How does the existing `capinn.py` CAPIN architecture perform when trained on the IEEE14 dataset?**

This experiment **imports the user's existing original `capinn.py` without editing it**. It preserves:

- `CapinModel` and all original `fit` / `predict_proba` behavior;
- XGBoost, Random Forest, Extra Trees, and the original MLP `(32, 16)` with 15 iterations;
- Original model hyperparameters (50 trees each), class/physics-guided sample weighting (`0.35` multiplier), optimized ensemble mixture (SLSQP), and optimized decision threshold;
- The original metric calculations' meaning (plus additional per-class reports).

**What must change**: The MSU/ORNL dataset contains relay voltage/current/frequency data. IEEE14 contains 132 historical directed line-flow / bus-injection measurements, so its input adapter/feature computation is **not identical** to the original relay feature computation. The original CAPIN feature builder creates zero features on IEEE14 unless a compatible adapter is provided.

The script provides two scientifically useful conditions:

| Condition | Command option | What it means |
|---|---|---|
| **Minimal practical CAPIN adaptation** | `--physics-mode ieee14` | Preserves original `CapinModel` training/ensemble; replaces the original relay-only feature generator with 75 transparent IEEE14 power-flow/temporal features and 4 candidate constraints |
| **Original extractor unchanged** | `--physics-mode original-relay` | Preserves the CAPIN training code and original feature generator exactly, which yields **zero extra physics/constraint features** for IEEE14 because its column names are different; an **architecture-only control**, not the physics-informed CAPIN approach |
| Raw input control | `--physics-mode none` | Uses the same ensemble on the 132 raw IEEE14 columns, without adapted constraints |

The IEEE14 feature adapter uses `Flow_a_b_t-0`, `Inj_i_t-0`, one-step temporal differences, and candidate signed bus-balance residuals. **Their sign and unit conventions have not been independently certified**; therefore the bus-balance residuals are labeled *candidate*, not verified AC power-flow / KCL. No voltage/current phasors are fabricated.

## Step 1 — Install without overwriting CAPIN

Download `IEEE14_Original_CAPIN_Minimal_Adaptation.zip` into `~/Downloads`.

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
unzip -n ~/Downloads/IEEE14_Original_CAPIN_Minimal_Adaptation.zip
ls -l capinn.py train_ieee14_original_capin.py data_external/IEEE14/IEEE14.csv
python -c 'import xgboost, sklearn, numpy, pandas; print("Dependencies OK")'
```

Do not rename, edit or replace `capinn.py`. The adapter imports and records its SHA-256 fingerprint.

## Step 2 — Sanity check the adapter

```bash
python train_ieee14_original_capin.py --self-test --capin-module ./capinn.py
```

Expected: `SELF-TEST PASSED: incidence signs, injection balance, isolation and constraint outputs`.

## Step 3 — Short end-to-end smoke test

```bash
mkdir -p results/ieee14_fullcapin_smoke
python -u train_ieee14_original_capin.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --normal-label 0 \
  --split chronological \
  --physics-mode ieee14 \
  --normalization as-written \
  --max-rows 12000 \
  --seed 2026 \
  --out_dir ./results/ieee14_fullcapin_smoke \
  2>&1 | tee ./results/ieee14_fullcapin_smoke/terminal_log.txt
```

`--max-rows` samples rows at intervals, so the old lag columns may no longer equal the previous *sampled* row. This **smoke test only confirms the code executes** and is not for publishing metrics. The existing `capinn.py` MLP may issue a nonfatal 15-iteration convergence warning.

## Step 4 — Full experiment: original CAPIN core + minimum IEEE14 feature adapter

This is the **primary experiment**. Chronological split: approximately 70% train, 15% validation, 15% test, with a three-row gap at partition boundaries. Labels: `0` normal, `1..30` attack (verified against `legend_label.txt`). No attack categories are withheld in this first run; test rows are chronologically later.

```bash
mkdir -p results/ieee14_fullcapin
python -u train_ieee14_original_capin.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --normal-label 0 \
  --split chronological \
  --physics-mode ieee14 \
  --normalization as-written \
  --seed 2026 \
  --save-model \
  --out_dir ./results/ieee14_fullcapin \
  2>&1 | tee ./results/ieee14_fullcapin/terminal_log.txt
```

The original CAPIN models are single-threaded in `capinn.py` (`n_jobs=1`), exactly as they were in the existing source. There is no `--workers` or `--n-estimators` option because **changing those would change CAPIN**. Full-data training needs significantly more memory than the smoke test; close memory-heavy apps if needed.

## Step 5 — Run the unchanged original relay feature builder as a control

This tells you exactly what happens when the original code meets incompatible IEEE14 columns, without pretending the missing physical measurements exist.

```bash
mkdir -p results/ieee14_originalrelay_control
python -u train_ieee14_original_capin.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --split chronological \
  --physics-mode original-relay \
  --normalization as-written \
  --seed 2026 \
  --out_dir ./results/ieee14_originalrelay_control \
  2>&1 | tee ./results/ieee14_originalrelay_control/terminal_log.txt
```

This should print `physics_features=0` and `constraint_scores=0` and still train the four-model CAPIN ensemble. The result is **not a physics-informed performance estimate**.

## Step 6 — Optional rigorous train-only normalization check

In the unmodified CAPIN `CapinModel._build_feature_matrix`, constraint percentile normalization is computed using the complete `PreparedData` (including unseen test observations). This is an **unlabeled preprocessing leakage** risk. For strict architecture fidelity, Step 4 uses `--normalization as-written`. For scientific robustness, rerun **the exact same ensemble-fitting method** with one minimal boundary-level normalization fix:

```bash
mkdir -p results/ieee14_fullcapin_leakage_safe
python -u train_ieee14_original_capin.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --split chronological \
  --physics-mode ieee14 \
  --normalization train-only \
  --seed 2026 \
  --out_dir ./results/ieee14_fullcapin_leakage_safe \
  2>&1 | tee ./results/ieee14_fullcapin_leakage_safe/terminal_log.txt
```

Here only constraint-feature normalization is fit to **training** examples. The classifier architecture and all original fit / threshold logic remain untouched. The script always imputes missing values using train-set medians, not the entire dataset, as a necessary data-loading hygiene improvement.

## Step 7 — Optional replay-only holdout (after the primary experiment)

Confirmed replay labels: `5,10,15,20,25,30`. To test an unseen attack behavior, exclude current and previous-three-step replay labels from train/validation:

```bash
mkdir -p results/ieee14_fullcapin_replay_holdout
python -u train_ieee14_original_capin.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --split chronological \
  --physics-mode ieee14 \
  --normalization train-only \
  --holdout-labels 5,10,15,20,25,30 \
  --seed 2026 \
  --out_dir ./results/ieee14_fullcapin_replay_holdout \
  2>&1 | tee ./results/ieee14_fullcapin_replay_holdout/terminal_log.txt
```

This is a separate and more difficult experiment. Holding out categories changes the number of training samples, and this test is *not numerically identical* to the previous Extra Trees holdout because it additionally excludes training windows containing replay labels in their history.

## Outputs

Each run saves:

- `model_comparison.csv`: accuracy, balanced accuracy, ROC-AUC, PR-AUC, F1, precision/recall, FPR/FNR, FP/FN/TP/TN, and threshold; the holdout runs also separate known vs unknown attack categories;
- `per_attack_class_rates.csv`: alarm rate and whether category was in training, so you can locate replay failures;
- `experiment_manifest.json`: train/test counts and dates, unchanged CAPIN file SHA-256, exact ensemble weights, hyperparameters inherited from `capinn.py`, preprocessing mode and limitations;
- `terminal_log.txt` if piped through `tee`;
- `capin_ieee14_trained_models.joblib` if `--save-model` was passed, holding the four trained learners, imputer, schemas, ensemble weights and threshold.

Summarize the primary metrics:

```bash
python - <<'PY'
import pandas as pd
for name in ('ieee14_fullcapin', 'ieee14_originalrelay_control'):
    p = f'results/{name}/model_comparison.csv'
    try:
        df = pd.read_csv(p)
        print('\n',name)
        print(df[['evaluation','accuracy','balanced_accuracy','roc_auc',
                  'recall','fpr','fn']].to_string(index=False))
    except FileNotFoundError:
        print('Missing:',p)
PY
```

## Interpretation and limitations

1. **Architecture fidelity**: This faithfully reuses the CAPIN implementation **in your project** (which itself reproduces the paper's described algorithm); it is not an independently authenticated author's software release.
2. **Input adapter is necessary**: IEEE14 has power flows and injections, not original relay voltage/current/frequency/protection logs. Its original 70 features / 8 constraint scores cannot simply be computed on IEEE14. The adapted 75 features / 4 scores **change feature semantics**, although the 4-classifier architecture and training weights remain unchanged.
3. **AC physics remains provisional**: Candidate bus-balance scores assume measured directed flows and approximate lossless power balance; physical sign/units and AC line losses have not been independently verified.
4. **Fair comparisons**: Compare `ieee14` versus `original-relay` within the same script/seed/split. Earlier Extra Trees results were trained with a different algorithm and, in holdout runs, possibly different row exclusions.
5. **Interpret attack types**: Accuracy and overall ROC-AUC can hide replay failure. Always inspect `per_attack_class_rates.csv`, especially class IDs 5,10,15,20,25,30.
6. **No real IEEE14 run has been performed in this package**. The adapter was tested end-to-end only on a 2,400-row **synthetic format-compatible smoke dataset**, where near-perfect scores are meaningless as research evidence. Your Mac must run the complete 500,000-row file.
