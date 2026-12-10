# IEEE14 — Experimental Graphs and Results

This summary was generated **from saved experiment CSVs**. It does not retrain models.

## Reading the comparisons

- **CAPIN-inspired Extra Trees** is not the original CAPIN architecture.
- **Original CAPIN four-learner ensemble** uses XGBoost, Random Forest, Extra Trees, and MLP with IEEE14-adapted inputs.
- Each holdout experiment has a different training set. The known/held-out subsets each include normal samples; their sample counts overlap.
- A high overall ROC-AUC can conceal almost zero replay detection. Check held-out recall and the replay chart.
- Candidate bus-balance features are not certified AC power-flow constraints until measurement signs/units are validated.
- Experiments in `smoke` folders are excluded unless `--include-smoke` is given.

![All experiment ROC-AUC](00_all_experiments_roc_auc.png)

## 1. Extra Trees — replay holdout

**Architecture:** CAPIN-inspired Extra Trees  
**Holdout:** Replay behavior held out (5, 10, 15, 20, 25, 30)  
**Source:** `/Users/luis_ceng/Research/CAPIN/results/ieee14_replay_holdout`

| Model | Evaluation | Samples | ROC-AUC | Balanced accuracy | Recall | FPR | Missed attacks | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw ML | all_test | 74,997 | 89.848% | 89.937% | 79.882% | 0.007% | 9,044 | 2 |
| Raw ML | known_attack_types | 65,954 | 100.000% | 99.995% | 99.997% | 0.007% | 1 | 2 |
| Raw ML | heldout_attack_types | 39,086 | 49.534% | 49.997% | 0.000% | 0.007% | 9,043 | 2 |
| Raw + temporal | all_test | 74,997 | 89.923% | 89.939% | 79.884% | 0.007% | 9,043 | 2 |
| Raw + temporal | known_attack_types | 65,954 | 100.000% | 99.995% | 99.997% | 0.007% | 1 | 2 |
| Raw + temporal | heldout_attack_types | 39,086 | 49.907% | 50.002% | 0.011% | 0.007% | 9,042 | 2 |
| Raw + bus balance | all_test | 74,997 | 89.973% | 89.944% | 79.891% | 0.003% | 9,040 | 1 |
| Raw + bus balance | known_attack_types | 65,954 | 100.000% | 99.998% | 100.000% | 0.003% | 0 | 1 |
| Raw + bus balance | heldout_attack_types | 39,086 | 50.156% | 50.015% | 0.033% | 0.003% | 9,040 | 1 |
| Raw + temporal + balance | all_test | 74,997 | 89.938% | 89.940% | 79.886% | 0.007% | 9,042 | 2 |
| Raw + temporal + balance | known_attack_types | 65,954 | 100.000% | 99.997% | 100.000% | 0.007% | 0 | 2 |
| Raw + temporal + balance | heldout_attack_types | 39,086 | 49.981% | 50.002% | 0.011% | 0.007% | 9,042 | 2 |

- [01 roc auc](01_ieee14_replay_holdout/01_roc_auc.png)
- [02 balanced accuracy](01_ieee14_replay_holdout/02_balanced_accuracy.png)
- [03 recall](01_ieee14_replay_holdout/03_recall.png)
- [04 missed attacks and false alarms](01_ieee14_replay_holdout/04_missed_attacks_and_false_alarms.png)
- [05 known vs heldout roc auc](01_ieee14_replay_holdout/05_known_vs_heldout_roc_auc.png)
- [06 known vs heldout recall](01_ieee14_replay_holdout/06_known_vs_heldout_recall.png)
- [07 replay recall zoom](01_ieee14_replay_holdout/07_replay_recall_zoom.png)
- [08 attack detection by behavior](01_ieee14_replay_holdout/08_attack_detection_by_behavior.png)
- [09 attack detection by family](01_ieee14_replay_holdout/09_attack_detection_by_family.png)
- [11 replay detection by model zoom](01_ieee14_replay_holdout/11_replay_detection_by_model_zoom.png)
- [10 attack class heatmap](01_ieee14_replay_holdout/10_attack_class_heatmap.png)

## 2. Extra Trees — combined holdout

**Architecture:** CAPIN-inspired Extra Trees  
**Holdout:** Combined attack family held out (21–30)  
**Source:** `/Users/luis_ceng/Research/CAPIN/results/ieee14_retrain`

| Model | Evaluation | Samples | ROC-AUC | Balanced accuracy | Recall | FPR | Missed attacks | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw ML | all_test | 74,997 | 89.869% | 89.936% | 79.875% | 0.003% | 9,047 | 1 |
| Raw ML | known_attack_types | 60,077 | 89.948% | 89.955% | 79.913% | 0.003% | 6,033 | 1 |
| Raw ML | heldout_attack_types | 44,963 | 89.708% | 89.898% | 79.799% | 0.003% | 3,014 | 1 |
| Raw + temporal | all_test | 74,997 | 89.941% | 89.956% | 79.922% | 0.010% | 9,026 | 3 |
| Raw + temporal | known_attack_types | 60,077 | 90.008% | 89.976% | 79.963% | 0.010% | 6,018 | 3 |
| Raw + temporal | heldout_attack_types | 44,963 | 89.806% | 89.915% | 79.839% | 0.010% | 3,008 | 3 |
| Raw + bus balance | all_test | 74,997 | 90.041% | 89.945% | 79.906% | 0.017% | 9,033 | 5 |
| Raw + bus balance | known_attack_types | 60,077 | 90.103% | 89.965% | 79.946% | 0.017% | 6,023 | 5 |
| Raw + bus balance | heldout_attack_types | 44,963 | 89.916% | 89.905% | 79.826% | 0.017% | 3,010 | 5 |
| Raw + temporal + balance | all_test | 74,997 | 90.061% | 89.963% | 79.926% | 0.000% | 9,024 | 0 |
| Raw + temporal + balance | known_attack_types | 60,077 | 90.230% | 89.986% | 79.973% | 0.000% | 6,015 | 0 |
| Raw + temporal + balance | heldout_attack_types | 44,963 | 89.720% | 89.916% | 79.832% | 0.000% | 3,009 | 0 |

- [01 roc auc](02_ieee14_retrain/01_roc_auc.png)
- [02 balanced accuracy](02_ieee14_retrain/02_balanced_accuracy.png)
- [03 recall](02_ieee14_retrain/03_recall.png)
- [04 missed attacks and false alarms](02_ieee14_retrain/04_missed_attacks_and_false_alarms.png)
- [05 known vs heldout roc auc](02_ieee14_retrain/05_known_vs_heldout_roc_auc.png)
- [06 known vs heldout recall](02_ieee14_retrain/06_known_vs_heldout_recall.png)
- [08 attack detection by behavior](02_ieee14_retrain/08_attack_detection_by_behavior.png)
- [09 attack detection by family](02_ieee14_retrain/09_attack_detection_by_family.png)
- [11 replay detection by model zoom](02_ieee14_retrain/11_replay_detection_by_model_zoom.png)
- [10 attack class heatmap](02_ieee14_retrain/10_attack_class_heatmap.png)

## 3. Full CAPIN — ieee14, as-written

**Architecture:** Original CAPIN four-learner ensemble  
**Holdout:** All attack types included  
**Source:** `/Users/luis_ceng/Research/CAPIN/results/ieee14_capin_organized/capin_ieee14_20261120_152730`

| Model | Evaluation | Samples | ROC-AUC | Balanced accuracy | Recall | FPR | Missed attacks | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CAPIN: adapted physics, as-written | all_test | 74,997 | 89.947% | 89.966% | 79.942% | 0.010% | 9,017 | 3 |

- [01 roc auc](03_capin_ieee14_20261120_152730/01_roc_auc.png)
- [02 balanced accuracy](03_capin_ieee14_20261120_152730/02_balanced_accuracy.png)
- [03 recall](03_capin_ieee14_20261120_152730/03_recall.png)
- [04 missed attacks and false alarms](03_capin_ieee14_20261120_152730/04_missed_attacks_and_false_alarms.png)
- [08 attack detection by behavior](03_capin_ieee14_20261120_152730/08_attack_detection_by_behavior.png)
- [09 attack detection by family](03_capin_ieee14_20261120_152730/09_attack_detection_by_family.png)
- [11 replay detection by model zoom](03_capin_ieee14_20261120_152730/11_replay_detection_by_model_zoom.png)
- [10 attack class heatmap](03_capin_ieee14_20261120_152730/10_attack_class_heatmap.png)

## 4. Full CAPIN — ieee14, as-written

**Architecture:** Original CAPIN four-learner ensemble  
**Holdout:** All attack types included  
**Source:** `/Users/luis_ceng/Research/CAPIN/results/ieee14_fullcapin`

| Model | Evaluation | Samples | ROC-AUC | Balanced accuracy | Recall | FPR | Missed attacks | False alarms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CAPIN: adapted physics, as-written | all_test | 74,997 | 89.947% | 89.966% | 79.942% | 0.010% | 9,017 | 3 |

- [01 roc auc](04_ieee14_fullcapin/01_roc_auc.png)
- [02 balanced accuracy](04_ieee14_fullcapin/02_balanced_accuracy.png)
- [03 recall](04_ieee14_fullcapin/03_recall.png)
- [04 missed attacks and false alarms](04_ieee14_fullcapin/04_missed_attacks_and_false_alarms.png)
- [08 attack detection by behavior](04_ieee14_fullcapin/08_attack_detection_by_behavior.png)
- [09 attack detection by family](04_ieee14_fullcapin/09_attack_detection_by_family.png)
- [11 replay detection by model zoom](04_ieee14_fullcapin/11_replay_detection_by_model_zoom.png)
- [10 attack class heatmap](04_ieee14_fullcapin/10_attack_class_heatmap.png)

## Source and reproducibility notes

- Keep your original `results/ieee14_retrain`, `results/ieee14_replay_holdout` and `results/ieee14_capin_organized` folders intact.
- The graphs are based on the `model_comparison.csv` and `per_attack_class_rates.csv` files from each run.
- `attack_detection_by_behavior.csv` and `attack_detection_by_family.csv` summarize weighted per-class alarm rates.
- Models lacking a held-out evaluation are not assigned an invented held-out score.
