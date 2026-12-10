# IEEE14 longer-history replay detection results

This is a **separate normal-versus-replay Extra Trees experiment**, not unchanged CAPIN.

Dataset rows: 500,000; lookback 200 previous steps; one-minute interval: 100.00%.

| Configuration | ROC-AUC | Replay recall | Normal FPR | TP | FN |
|---|---:|---:|---:|---:|---:|
| Baseline: four-step history | 0.499 | 5.20% | 5.31% | 470 | 8,573 |
| ML: history + 200-step context | 0.500 | 4.00% | 4.10% | 362 | 8,681 |
| ML: history + 200-step exact match | 0.709 | 45.80% | 4.95% | 4,142 | 4,901 |
| ML: history + 200-step context + exact match | 0.716 | 46.79% | 6.51% | 4,231 | 4,812 |
| Rule: exact-match lookup | 0.715 | 42.95% | 0.00% | 3,884 | 5,159 |

## Notes
- Exact lookup uses an online 200-step history and may detect copy/replay, but not all attacks.
- The deterministic exact-match rule is not threshold-calibrated; its FPR arises from matching normal rows.
- ML thresholds are selected using only normal validation scores at the requested FPR.
- Windows are built without future samples or class labels, including at test time.
- This test reuses a dataset whose replay ages were already inspected: report as exploratory.
- Full CAPIN requires a separate adaptation of this longer-history feature module.
