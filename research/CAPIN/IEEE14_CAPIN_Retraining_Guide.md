# IEEE14 CAPIN-Inspired Retraining: Experiment 4

## Goal
Retest whether physics-informed features improve false-data injection detection using the
IEEE14 part of the FDIA-SyntheticMicroGrid dataset (500,000 observations, 132 flow/injection
measurements across four lagged time steps, timestamp and a 31-class label).

**Methodology restriction:** This is an Extra Trees feature-ablation benchmark on new data,
not the original CAPIN ensemble. It includes **candidate lossless/DC bus balance residuals**
assuming `Flow_i_j_t-k` represents signed active power flow from i to j and `Inj_i_t-k`
is the matching injection. The source dataset's units, signs, and line loss model must be
verified before describing these as physical-law checks. It is not a full AC power-flow model.

## Before running — check label legend

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
cat ~/Downloads/legend_label.txt
```

Verify that ID **0** means **benign** and 1–30 are attack categories. Inspect how label
IDs correspond to injection method, targeting strategy and behavioral family. Default
holdout IDs `21-30` are a **provisional** selection; change this after reading the legend
to select meaningful novel attack families. If ID 0 is not benign, pass the correct ID
using `--normal-label`.

## Installation

Place `train_ieee14_capin_adapted.py` in `~/Research/CAPIN/`, then:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn
python train_ieee14_capin_adapted.py --help
```

No modification of `capinn.py` is necessary. Prior experiments/results remain intact.

## Fast smoke test (subset of 12,000 evenly spaced rows)

```bash
python -u train_ieee14_capin_adapted.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --normal-label 0 \
  --holdout-labels 21-30 \
  --max-rows 12000 --n-estimators 15 \
  --out_dir ./results/ieee14_smoke
```

This is an execution smoke test, **not** a reportable 500,000-row benchmark.

## Full 500,000-row training and evaluation

```bash
mkdir -p ./results/ieee14_retrain
python -u train_ieee14_capin_adapted.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --normal-label 0 \
  --holdout-labels 21-30 \
  --seed 2026 --n-estimators 60 --workers 4 \
  --out_dir ./results/ieee14_retrain \
  2>&1 | tee ./results/ieee14_retrain/terminal_log.txt
```

The code reads the full CSV, sorts by parsed timestamp (`dayfirst=True`), drops three
rows around the two chronological split boundaries to reduce direct lag-window overlap,
and uses 70%/15%/15% chronology. It filters held-out attack categories from both
training and validation, but includes them in the final test partition. Only train
rows determine imputations and supervised model parameters; only validation rows
select the detection threshold. No timestamp or label is used as a model input.

Default `--train-cap 0` trains on all eligible training rows. If computation or memory
is tight, run an exploratory variant with `--train-cap 100000` and report that cap.

## Four model configurations

1. **Raw ML:** 132 measured lagged flow/injection channels only.
2. **Raw + CAPIN-style temporal:** Add aggregate magnitude/variability and temporal
   change features, without relying on network physics.
3. **Raw + candidate bus balance:** Add signed incidence mismatch and relative
   residual features for 13 observed bus injections, across four lags. **Not yet
   validated AC physics**.
4. **Raw + temporal + bus balance:** Combine the above feature groups.

All four use the same ExtraTrees model, split, seed, and threshold-selection rule
for a fair feature-group comparison. This explicitly differs from CAPIN's full
XGBoost/RandomForest/ExtraTrees/MLP ensemble and sample weighting.

## Result files

- `model_comparison.csv`: all-test, known-category, and unseen-category performance:
  accuracy, balanced accuracy, ROC-AUC, PR-AUC, F1, FPR, recall, and confusion counts.
- `per_attack_class_rates.csv`: per-label alarm rate and whether each label was seen
  during training (benign ID alarm rate is FPR, not detection recall).
- `bus_balance_diagnostics.csv`: median and 95th-percentile candidate residuals on
  train benign, test benign, and test attack observations.
- `experiment_manifest.json`: class counts, split sizes, time coverage, duplicate
  timestamps, overlap diagnostics and assumptions.

Inspect results:

```bash
python - <<'PY'
import pandas as pd
p='results/ieee14_retrain/'
r=pd.read_csv(p+'model_comparison.csv')
print(r[['configuration','evaluation','samples','balanced_accuracy',
         'roc_auc','pr_auc','fpr','recall','fp','fn']].to_string(index=False))
print('\nPer attack-category rates:')
print(pd.read_csv(p+'per_attack_class_rates.csv').to_string(index=False))
PY
```

## Critical interpretation limitations

- Never claim actual IEEE14 results until run against `IEEE14.csv` on the Mac.
- High performance on known attack classes does not establish resilience to unseen
  attack strategies. Prioritize the held-out-category evaluation.
- `21-30` may mix or cluster attack types; use `legend_label.txt` to design a scientifically
  justified family holdout.
- The dataset might contain temporal autocorrelation and overlapping lagged windows.
  Purging three neighboring rows prevents **local** overlap but does not establish
  independence or rule out duplicated trajectories.
- Labels `label_multi` may refer to a single snapshot or time window; verify timing.
- Actual AC line-loss conservation and missing bus-1 injection make the incidence
  feature a useful **candidate consistency statistic**, not a verified KCL residual.
- Use any improvements as **within-dataset comparisons**, not direct evidence of
  cross-dataset weight transfer from the original MSU/ORNL model.
