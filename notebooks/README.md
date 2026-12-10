# Notebook index — current synthetic IEEE14 research

Run in numerical order when reproducing from scratch. To reproduce an individual stage, use the archived outputs listed below instead of rerunning upstream notebooks. The two 07B notebooks are historical nonlinear solver investigations, not two qualified detectors. No Notebook 10 is supplied.

## Execution and environment

1. Open the linked notebook in a fresh Google Colab CPU runtime (or a compatible Jupyter environment). Read each introductory Markdown section.
2. Upload the exact required ZIP files from [data/archives](../data/archives/README.md), keeping the names expected by the loader. Supply only one intended version per dependency; optional labels enable additional pilot evaluation in some notebooks.
3. Execute cells sequentially. Check source hashes, schema assertions and numerical checks before interpreting outputs.
4. Save exported ZIPs separately from originals, compare result tables and manifests, and record runtime/library versions. No final test scoring during development.

Notebook 01 and new simulations in 09C2 specify `pandapower==3.2.2` and `pandas==2.2.3`. Other stages use combinations of NumPy, pandas, SciPy, scikit-learn, PyTorch and matplotlib; 01 also uses NetworkX. Use each notebook's imports, setup and recorded versions; the root requirements.txt is currently empty and is not a validated environment lock. CPU timings are environment-specific.

## Input archive key

| Key | ZIP |
|---|---|
| G | [ieee14_generated.zip](../data/archives/ieee14_generated.zip) |
| L | [ieee14_labeled_pilot_v1.zip](../data/archives/ieee14_labeled_pilot_v1.zip) |
| Q | [ieee14_anomaly_qualification.zip](../data/archives/ieee14_anomaly_qualification.zip) |
| M1 | [ieee14_M1_supervised_v1.zip](../data/archives/ieee14_M1_supervised_v1.zip) |
| M1D | [ieee14_M1_diagnostics_v1.zip](../data/archives/ieee14_M1_diagnostics_v1.zip) |
| M2 | [ieee14_M2_normal_only_v1.zip](../data/archives/ieee14_M2_normal_only_v1.zip) |
| O | [ieee14_M3_observability_v1.zip](../data/archives/ieee14_M3_observability_v1.zip) |
| P | [ieee14_M3_non_iterative_v1.zip](../data/archives/ieee14_M3_non_iterative_v1.zip) |
| S | [ieee14_M3_solver_diagnostics_v1.zip](../data/archives/ieee14_M3_solver_diagnostics_v1.zip) |
| A | [ieee14_M4A_extended_reproduction_v1.zip](../data/archives/ieee14_M4A_extended_reproduction_v1.zip) |
| B | [ieee14_M4B_reproduction_v1.zip](../data/archives/ieee14_M4B_reproduction_v1.zip) |
| C | [ieee14_M4C_reproduction_v1.zip](../data/archives/ieee14_M4C_reproduction_v1.zip) |
| D | [ieee14_M4C_temporal_reproduction_v1.zip](../data/archives/ieee14_M4C_temporal_reproduction_v1.zip) |

## Execution order

| Notebook | Purpose | Input keys | Export / results |
|---|---|---|---|
| [01 — Data Generation](01_IEEE14_Data_Generation.ipynb) | Generate original ACPF and ACOPF data | — | [ieee14_generated.zip](../data/archives/ieee14_generated.zip) |
| [02 — Data Validation](02_IEEE14_Data_Validation.ipynb) | Qualify original datasets | G | — · [Results](../results/02_data_validation/) |
| [03 — Anomaly Generation](03_IEEE14_Anomaly_Generation.ipynb) | Create paired anomaly pilot | G | [ieee14_labeled_pilot_v1.zip](../data/archives/ieee14_labeled_pilot_v1.zip) |
| [04 — Anomaly Validation](04_IEEE14_Anomaly_Validation.ipynb) | Audit labels and freeze test IDs | G, L | [ieee14_anomaly_qualification.zip](../data/archives/ieee14_anomaly_qualification.zip) · [Results](../results/04_anomaly_validation/) |
| [05 — Supervised Baseline](05_IEEE14_Supervised_Baseline.ipynb) | M1-A supervised MLP | L, Q | [ieee14_M1_supervised_v1.zip](../data/archives/ieee14_M1_supervised_v1.zip) · [Results](../results/05_supervised_baseline/M1-A/) |
| [05B — Supervised Diagnostics](05B_IEEE14_Supervised_Diagnostics.ipynb) | M1 alternative losses and baselines | L, Q, M1 | [ieee14_M1_diagnostics_v1.zip](../data/archives/ieee14_M1_diagnostics_v1.zip) · [Results](../results/05_supervised_baseline/diagnostics/) |
| [06 — Normal Only Baseline](06_IEEE14_Normal_Only_Baseline.ipynb) | M2 normal-only autoencoder | L, Q | [ieee14_M2_normal_only_v1.zip](../data/archives/ieee14_M2_normal_only_v1.zip) · [Results](../results/06_normal_only_baseline/M2/) |
| [07A — Physical Observability Analysis](07A_IEEE14_Physical_Observability_Analysis.ipynb) | AC operator and rank analysis | G | [ieee14_M3_observability_v1.zip](../data/archives/ieee14_M3_observability_v1.zip) · [Results](../results/07_physics_based_baseline/observability/) |
| [07B — Physics Based Baseline](07B_IEEE14_Physics_Based_Baseline.ipynb) | Original nonlinear solver experiment | G, L, Q, O | — · [Results](../results/07_physics_based_baseline/solver_diagnostics/) |
| [07B — Physics Based Solver Experiments](07B_IEEE14_Physics_Based_Solver_Experiments.ipynb) | Extended nonlinear solver diagnostics | G, L, Q, O | [ieee14_M3_solver_diagnostics_v1.zip](../data/archives/ieee14_M3_solver_diagnostics_v1.zip) · [Results](../results/07_physics_based_baseline/solver_diagnostics/) |
| [07C — Non Iterative Physics Baseline](07C_IEEE14_Non_Iterative_Physics_Baseline.ipynb) | M3-B fixed projection | G, L, Q, O | [ieee14_M3_non_iterative_v1.zip](../data/archives/ieee14_M3_non_iterative_v1.zip) · [Results](../results/07_physics_based_baseline/M3-B/) |
| [08 — Baseline Comparative Analysis](08_IEEE14_Baseline_Comparative_Analysis.ipynb) | Compare baseline validation scores | M1, M1D, M2, P, S, Q | [ieee14_baseline_comparison_v1.zip](../data/archives/ieee14_baseline_comparison_v1.zip) · [Results](../results/08_baseline_comparison/) |
| [08B — Physical Detector Robustness](08B_IEEE14_Physical_Detector_Robustness.ipynb) | Noise, parameter mismatch, missing measurements | G, O, P | [ieee14_M3_robustness_v1.zip](../data/archives/ieee14_M3_robustness_v1.zip) · [Results](../results/08B_physical_detector_robustness/) |
| [09A — M4A Adaptive Mathematical Detector](09A_IEEE14_M4A_Adaptive_Mathematical_Detector.ipynb) | Adaptive references and covariance | G, O, P | [ieee14_M4A_exploration_v1.zip](../data/archives/ieee14_M4A_exploration_v1.zip) · [Results](../results/09A_M4A_exploration/) |
| [09A2 — M4A Extended Analysis](09A2_IEEE14_M4A_Extended_Analysis.ipynb) | Reference count, covariance and stress tests | G, O, P; L, Q optional | [ieee14_M4A_extended_v1.zip](../data/archives/ieee14_M4A_extended_v1.zip) · [Results](../results/09A2_M4A_extended/) |
| [09B — M4B Physics Constrained Neural Detector](09B_IEEE14_M4B_Physics_Constrained_Neural_Detector.ipynb) | Learned versus explicit AC decoder | G, O, P; L, Q optional | [ieee14_M4B_exploration_v1.zip](../data/archives/ieee14_M4B_exploration_v1.zip) · [Results](../results/09B_M4B_exploration/) |
| [09B2 — M4B Residual Decomposition](09B2_IEEE14_M4B_Residual_Decomposition.ipynb) | Frozen encoders, physical projection and correction | G, O, P, B, A; L, Q for labeled evaluation | [ieee14_M4B_residual_v1.zip](../data/archives/ieee14_M4B_residual_v1.zip) · [Results](../results/09B2_M4B_residual/) |
| [09C — M4C Predictive Physics Architecture](09C_IEEE14_M4C_Predictive_Physics_Architecture.ipynb) | Causal prediction and residual decomposition | G, O, P; L, Q optional | [ieee14_M4C_exploration_v1.zip](../data/archives/ieee14_M4C_exploration_v1.zip) · [Results](../results/09C_M4C_exploration/) |
| [09C2 — M4C Temporal Consistency Analysis](09C2_IEEE14_M4C_Temporal_Consistency_Analysis.ipynb) | History/horizon sweep, additional trajectories | G, O, P | [ieee14_M4C_temporal_v1.zip](../data/archives/ieee14_M4C_temporal_v1.zip) · [Results](../results/09C2_M4C_temporal/) |
| [09D — M4 Comparative Architecture Evaluation](09D_IEEE14_M4_Comparative_Architecture_Evaluation.ipynb) | Matched final-snapshot comparison | G, O, P, A, B, C, D | [ieee14_M4_comparison_v1.zip](../data/archives/ieee14_M4_comparison_v1.zip) · [Results](../results/09D_M4_comparison/) |

A/B/C/D denote the preferred reproduction archives for later notebook loaders; documented original variants may be accepted as fallbacks. Use the version with the required contents and record which was selected. In particular, 09D requires additional trajectories from the 09C2 reproduction, not a temporal archive with no new simulation outputs.

## Known 09D export issue

The committed D9 export cell reads source paths from variables `G,O,P,M,B,C,D` after those names may have been reused for arrays, causing an AttributeError (`numpy.ndarray` has no attribute `name`). Existing reproduction results are preserved. For a fresh run, save the selected source-file hashes immediately after the initial loader has resolved all seven Paths, before model evaluation. In D9 use that saved dictionary instead of recomputing hashes from reused variables. Record actual loaded paths rather than guessing among multiple archives. This README documents the workaround; notebook code is intentionally unchanged.

## Evaluation guardrails

Original split: fit/train 0–2, development/validation 3, reserved 4. M4: fit 0–1, calibration 2, development 3 and later 100–105, reserved 4. Preserve overlapping windows within trajectories. Compare identical scoring horizons and calibration policies; 09D scores only the final snapshot. No controlled attack evaluation or final test claim is supported.
