# Experimental results

Current synthetic IEEE14 outputs are separate from [historical CAPIN results](../research/CAPIN/results/). Consult configuration and integrity manifests before comparing. Original and `reproduction/` subdirectories represent different executions, not independent new test populations.

## Results index

| Stage | Output directory |
|---|---|
| 02 — Qualify original datasets | [02_data_validation](02_data_validation/) |
| 04 — Audit labels and freeze test IDs | [04_anomaly_validation](04_anomaly_validation/) |
| 05 — M1-A supervised MLP | [05_supervised_baseline/M1-A](05_supervised_baseline/M1-A/) |
| 05B — M1 alternative losses and baselines | [05_supervised_baseline/diagnostics](05_supervised_baseline/diagnostics/) |
| 06 — M2 normal-only autoencoder | [06_normal_only_baseline/M2](06_normal_only_baseline/M2/) |
| 07A — AC operator and rank analysis | [07_physics_based_baseline/observability](07_physics_based_baseline/observability/) |
| 07B — Original nonlinear solver experiment | [07_physics_based_baseline/solver_diagnostics](07_physics_based_baseline/solver_diagnostics/) |
| 07C — M3-B fixed projection | [07_physics_based_baseline/M3-B](07_physics_based_baseline/M3-B/) |
| 08 — Compare baseline validation scores | [08_baseline_comparison](08_baseline_comparison/) |
| 08B — Noise, parameter mismatch, missing measurements | [08B_physical_detector_robustness](08B_physical_detector_robustness/) |
| 09A — Adaptive references and covariance | [09A_M4A_exploration](09A_M4A_exploration/) |
| 09A2 — Reference count, covariance and stress tests | [09A2_M4A_extended](09A2_M4A_extended/) |
| 09B — Learned versus explicit AC decoder | [09B_M4B_exploration](09B_M4B_exploration/) |
| 09B2 — Frozen encoders, physical projection and correction | [09B2_M4B_residual](09B2_M4B_residual/) |
| 09C — Causal prediction and residual decomposition | [09C_M4C_exploration](09C_M4C_exploration/) |
| 09C2 — History/horizon sweep, additional trajectories | [09C2_M4C_temporal](09C2_M4C_temporal/) |
| 09D — Matched final-snapshot comparison | [09D_M4_comparison](09D_M4_comparison/) |

## Matched architecture comparison (09D)

Source: [reproduction configuration](09D_M4_comparison/reproduction/config.json), [noise summary](09D_M4_comparison/reproduction/noise_summary.csv) and [timing](09D_M4_comparison/reproduction/timing.csv). Fit 0–1, calibration 2, development 3 and 100–105. New development pool: 1,502 windows; final snapshot only.

| Rule | FPR at zero background noise | AUROC at 0.05 MW heterogeneous background, condition-specific |
|---|---:|---:|
| Fixed Euclidean | 7.99% | 0.763910 |
| M4-A Euclidean | 2.46% | 0.764018 |
| M4-A shared covariance | 1.86% | 0.790744 |
| M4-B shared covariance | 4.77% | 0.790468 |
| M4-C shared covariance | 5.59% | 0.790635 |

Zero-noise rows use frozen calibration and 0.05 MW added random corruption; recall and AUROC are 1.0 for these physical rules. At 0.05 MW heterogeneous background, M4-A shared covariance has 100% frozen FPR; with representative condition-specific calibration its FPR is 4.84%, recall 37.84%. The recalibrated score also changes covariance, not just threshold. This is not a deployment-ready calibration method.

Median physical-score timing in the Colab reproduction: fixed 12.736 µs, A 25.9615 µs, B 692.236 µs, C 724.0805 µs (median of seed medians for neural models). These measurements are for Euclidean physical scoring only; do not infer shared-covariance cost or end-to-end latency.

## Interpretation

`noise_results.csv` contains individual configuration/seed/trajectory aggregate evaluations, not individual observation scores. `noise_summary.csv` aggregates results; `recovery.csv` reports correction experiments; `transitions.csv` reports operating-condition groups; `thresholds.csv` records calibrated thresholds. `config.json` captures protocol and provenance; `sha256.json` checks exported files. Use AUROC/AP for ranking, TPR/FPR for thresholded decisions, and RMSE for recovery; do not compare precision across unequal prevalence. Overlapping windows and shared development data preclude independent-sample significance claims. The current project has not scored reserved trajectory 4 or evaluated controlled adversarial attacks.
