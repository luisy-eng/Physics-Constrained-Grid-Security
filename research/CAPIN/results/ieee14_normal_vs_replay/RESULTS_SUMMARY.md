# IEEE14: Can we distinguish NORMAL vs REPLAY from the measured data?

- Dataset rows read: 500,000
- Training labels: 0 vs [5, 10, 15, 20, 25, 30] only
- Chronological partitions: 70% / 15% / 15%, with 3-row gaps
- Held-out normal samples: 30,043
- Held-out replay samples: 9,043
- Primary decision threshold: validation NORMAL 5.0% false alarm budget
- Best test ROC-AUC: **0.5030** (History + temporal + candidate balance)
- That model's replay recall: **5.04%**, actual test FPR **5.08%**

## Interpretation
ROC-AUC near 0.5 indicates little ranking separation; larger values indicate some measurable discrimination.
Compare recall **at the same validation-calibrated false-alarm budget**, not only ordinary accuracy.
Compare clean-history_test with all_test to assess whether attack-containing past windows matter.
Check exact overlap results, but lack of exact matches does not rule out approximate or partial replays.
This is a dedicated Extra Trees diagnostic, not the original full CAPIN ensemble.
Candidate bus-balance features are not verified AC conservation equations.

## Files
model_comparison.csv, replay_by_class.csv, top_feature_importance.csv, test_scores.csv, overlap_diagnostics.json, experiment_manifest.json, charts/*.png
