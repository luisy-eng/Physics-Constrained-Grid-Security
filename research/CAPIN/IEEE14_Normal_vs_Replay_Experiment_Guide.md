# Experiment 8 — IEEE14 Normal vs Replay Distinguishability

## Objective

Find out whether a dedicated supervised detector, **trained to distinguish normal observations from replay attacks only**, can reliably detect replay behavior from the measurements in `IEEE14.csv`.

Earlier multi-attack Extra Trees experiments reported almost zero replay recall even when the overall ROC-AUC was near 90%. Here, we deliberately focus the training target on the difficult distinction. **This is a new diagnostic Extra Trees experiment, not a run of the full original CAPIN ensemble.**

## Label definitions

- Normal: `label_multi = 0`
- Replay: `label_multi = 5, 10, 15, 20, 25, 30`
- Excluded from the binary classifier: all other attack classes

Note: other attacks remain in the original chronological data used to determine past measurements; they are not incorrectly converted into normal samples.

## Four model configurations

All four train the same Extra Trees classifier, with only the input features changed:

| Experiment | Inputs | Core question |
|---|---|---|
| A. Current only | 33 current (`t-0`) flow/injection measurements | Is replay recognizable without history? |
| B. Four-step history | 132 measurements (`t-0..t-3`) | Does recent history help? |
| C. History + temporal changes | All 132 + current-minus-history differences and summary changes | Do explicit short-term deviations help? |
| D. History + temporal + candidate balance | C + signed/relative candidate bus-balance residuals | Do approximated grid-consistency signals help? |

*Candidate bus balance is not independently validated AC power flow.* It is a signed incidence approximation assuming consistent flow direction and units.

## Why this test is more rigorous than random sampling

The script sorts **all 500,000 original records by time**, divides that full timeline into approximately 70% training, 15% validation, 15% testing, and leaves a three-row gap on both sides of each partition boundary. Only **then** does it filter each partition to normal/replay labels. This prevents a shuffled random split from placing adjacent overlapping four-step windows into the training and test sets.

It chooses a detection threshold from **validation normal samples only**, targeting a 5% validation false-positive rate. Actual test-set FPR may differ. It never uses timestamps or labels as prediction inputs, and any imputation uses training data only.

A separate **clean-history** result is reported for observations whose preceding three rows were all normal; this tests whether previous-attack contamination affects conclusions. This subset is naturally much smaller.

## Mac Terminal: install

Download `IEEE14_Normal_vs_Replay_Package.zip` into `~/Downloads`, then:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
unzip -n ~/Downloads/IEEE14_Normal_vs_Replay_Package.zip
python ieee14_normal_vs_replay.py --self-test
```

If plotting dependencies are missing:

```bash
python -m pip install numpy pandas scikit-learn matplotlib
```

## Optional small workflow check

This is a **smoke test**, not scientifically interpretable performance:

```bash
python -u ieee14_normal_vs_replay.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --max-rows 12000 \
  --n-estimators 15 \
  --workers 4 \
  --out_dir ./results/ieee14_normal_vs_replay_smoke
```

`--max-rows` takes a chronological prefix, **not evenly spaced records**, because the latter would invalidate interpretation of lagged measurements.

## Main experiment: all 500,000 rows

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
mkdir -p results/ieee14_normal_vs_replay

python -u ieee14_normal_vs_replay.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --seed 2026 \
  --n-estimators 60 \
  --workers 4 \
  --target-fpr 0.05 \
  --out_dir ./results/ieee14_normal_vs_replay \
  2>&1 | tee ./results/ieee14_normal_vs_replay/terminal_log.txt
```

The run prints the training/validation/test class counts before fitting and the classification metrics after training each of the four configurations. It may use several GB of memory as it builds and fits the feature matrices on your Mac.

## Output files

```text
results/ieee14_normal_vs_replay/
  terminal_log.txt
  RESULTS_SUMMARY.md
  model_comparison.csv
  replay_by_class.csv
  top_feature_importance.csv
  test_scores.csv
  overlap_diagnostics.json
  experiment_manifest.json
  charts/
    01_roc_auc.png
    02_replay_detection.png
    03_roc_curves.png
    04_precision_recall.png
    05_probability_overlap.png
    06_replay_by_class.png
```

To print the key comparison:

```bash
python - <<'PY'
import pandas as pd
p='results/ieee14_normal_vs_replay/model_comparison.csv'
df=pd.read_csv(p)
print(df[['configuration','evaluation','n_normal','n_replay',
          'roc_auc','average_precision','recall','fpr','tp','fn','fp']]
      .to_string(index=False))
PY
```

View the graphs:

```bash
open ./results/ieee14_normal_vs_replay/charts
```

## Interpretation

- **ROC-AUC near 0.50**: little ranking separation between normal and replay, suggesting the information or model used is insufficient for this distinction.
- **ROC-AUC substantially above 0.50**: some discriminative information exists when replay is explicitly trained as the target.
- **Replay recall at a fixed false-alarm budget**: directly tells us what percentage of replay records are found when false alarms must be kept within a practical range. This threshold is selected on validation normal records only.
- **Precision–recall**: important because normal (~40%) and replay (~12%) have unequal counts in the full data; when selecting only normal/replay, replay is roughly 23% of eligible samples.
- **Clean-history result**: examines whether historical windows containing previously attacked measurements have influenced the result. Interpret smaller groups cautiously.
- **Exact duplicates**: compares the full set of 33 current measurements from normal and replay observations in the test period. A zero count does not rule out a replay of an older record, partial channel replay, altered precision, or near copies.

**Do not interpret this as proof that any model can/cannot detect replay attacks.** It is a controlled comparison of four feature sets for one supervised classifier. Nor does a model obtaining ROC-AUC around 0.5 prove cryptographic or physical indistinguishability. It suggests the information and features used may be insufficient under this protocol.

## What to share for interpretation

Upload `model_comparison.csv`, `replay_by_class.csv`, `overlap_diagnostics.json`, and `experiment_manifest.json`; the plots will help communicate your findings but are not required for the numerical analysis.
