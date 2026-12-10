# IEEE14 — CAPIN Experimental Results

**Run folder:** `capin_ieee14_20261120_152730`  
**Configuration:** `Original CAPIN core | ieee14 | as-written`  
**Dataset:** `./data_external/IEEE14/IEEE14.csv`  
**Original CAPIN:** `./capinn.py` (source SHA-256 saved in manifest)  
**Wall time:** 6.8 minutes  
**Train / validation / test:** 349,997 / 74,994 / 74,997 rows  
**Measured columns:** 132 raw, 75 adapted physics, 4 candidate constraints  
**Learners:** XGBClassifier, RandomForestClassifier, ExtraTreesClassifier, Pipeline  
**Ensemble weights:** 0.3193, 0.3618, 0.1397, 0.1792  
**Decision threshold:** 0.4950

## 1. Summary metrics

| Evaluation | Samples | Accuracy | Balanced acc. | ROC-AUC | PR-AUC | Recall | FPR | FN | FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_test | 74997 | 87.973% | 89.966% | 89.947% | 95.003% | 79.942% | 0.010% | 9017 | 3 |

## 2. Detection by attack behavior

| Behavior | Test attacks | Approx. detected | Detection rate |
| --- | --- | --- | --- |
| pulse | 9099 | 9099 | 100.000% |
| ramp | 8818 | 8818 | 100.000% |
| random | 8980 | 8980 | 100.000% |
| replay | 9043 | 26 | 0.288% |
| step | 9014 | 9014 | 100.000% |

## 3. Detection by attack family

| Family | Test attacks | Approx. detected | Detection rate |
| --- | --- | --- | --- |
| additive | 14958 | 11903 | 79.576% |
| combined | 14920 | 11916 | 79.866% |
| deductive | 15076 | 12118 | 80.379% |

## 4. Per-class attack detection

| ID | Type / target / behavior | Samples | Alarm rate | Seen in training |
| --- | --- | --- | --- | --- |
| 0 | normal | 30043 | 0.010% | yes |
| 1 | additive / random_node / step | 1521 | 100.000% | yes |
| 2 | additive / random_node / ramp | 1445 | 100.000% | yes |
| 3 | additive / random_node / pulse | 1568 | 100.000% | yes |
| 4 | additive / random_node / random | 1462 | 100.000% | yes |
| 5 | additive / random_node / replay | 1530 | 0.261% | yes |
| 6 | additive / vulnerable_node / step | 1481 | 100.000% | yes |
| 7 | additive / vulnerable_node / ramp | 1445 | 100.000% | yes |
| 8 | additive / vulnerable_node / pulse | 1494 | 100.000% | yes |
| 9 | additive / vulnerable_node / random | 1479 | 100.000% | yes |
| 10 | additive / vulnerable_node / replay | 1533 | 0.261% | yes |
| 11 | deductive / random_node / step | 1520 | 100.000% | yes |
| 12 | deductive / random_node / ramp | 1473 | 100.000% | yes |
| 13 | deductive / random_node / pulse | 1498 | 100.000% | yes |
| 14 | deductive / random_node / random | 1545 | 100.000% | yes |
| 15 | deductive / random_node / replay | 1447 | 0.276% | yes |
| 16 | deductive / vulnerable_node / step | 1498 | 100.000% | yes |
| 17 | deductive / vulnerable_node / ramp | 1540 | 100.000% | yes |
| 18 | deductive / vulnerable_node / pulse | 1528 | 100.000% | yes |
| 19 | deductive / vulnerable_node / random | 1506 | 100.000% | yes |
| 20 | deductive / vulnerable_node / replay | 1521 | 0.394% | yes |
| 21 | combined / random_node / step | 1481 | 100.000% | yes |
| 22 | combined / random_node / ramp | 1458 | 100.000% | yes |
| 23 | combined / random_node / pulse | 1458 | 100.000% | yes |
| 24 | combined / random_node / random | 1503 | 100.000% | yes |
| 25 | combined / random_node / replay | 1491 | 0.201% | yes |
| 26 | combined / vulnerable_node / step | 1513 | 100.000% | yes |
| 27 | combined / vulnerable_node / ramp | 1457 | 100.000% | yes |
| 28 | combined / vulnerable_node / pulse | 1553 | 100.000% | yes |
| 29 | combined / vulnerable_node / random | 1485 | 100.000% | yes |
| 30 | combined / vulnerable_node / replay | 1521 | 0.329% | yes |

## 5. Interpretation and limitations

- This is the **original CAPIN training/ensemble architecture** imported from `capinn.py`,
  but IEEE14 requires adapted physics features because it has flows and injections rather than relay phasors.
- The `ieee14` feature mode uses **candidate** signed bus-power-balance relationships.
  These are not certified AC power-flow equations until measurement units, directions and line losses are validated.
- `as-written` normalization reproduces the CAPIN implementation's use of the full dataset
  to normalize constraint features, which is an unlabeled test-data leakage risk.
- A chronological split tests later observations, not unseen attack mechanisms unless `--holdout-labels` is specified.
- Per-behavior *estimated detected* counts are rounded sums of per-class alarm-rate × sample-count.
- Results cannot be compared directly with earlier Extra Trees-only runs as identical CAPIN implementations.

## 6. Saved outputs

- `terminal_log.txt`: original run log
- `model_comparison.csv`: complete metrics
- `per_attack_class_rates.csv`: original class-level alarm rates
- `attack_class_labeled.csv`: human-readable label legend with results
- `attack_behavior_summary.csv`: step/ramp/pulse/random/replay summaries
- `attack_family_summary.csv`: additive/deductive/combined summaries
- `experiment_manifest.json`: model weights, splits, code fingerprint, limitations
- `run_metadata.json`: exact command and runtime
- `charts/attack_detection_by_behavior.png`: visualization (if matplotlib is installed)
- `capin_ieee14_trained_models.joblib`: trained models (if --save-model enabled)
