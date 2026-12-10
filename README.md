# Physics-Constrained Grid Security

Independent graduate research in electrical and computer engineering at the University of Hawaii at Manoa, informed by broader STRATOS research objectives. This project investigates how explicit electrical laws, statistical uncertainty, temporal information and trusted measurements can support reliable anomaly detection and, ultimately, adversarial robustness and mitigation in power systems.

**Current checkpoint: Notebook 09D completed; Notebook 10 (architectural ablation) paused.** The M4 architectures are independent alternatives, not an ensemble or a finalized operational detector.

## Start here

| Area | Documentation |
|---|---|
| Research history and motivation | [Historical research](research/README.md) · [CAPIN](research/CAPIN/README.md) |
| Reproduce current experiments | [Notebook index](notebooks/README.md) · [Archive guide](data/archives/README.md) |
| Understand the data | [Data](data/README.md) · [Generated](data/generated/README.md) · [Anomalies](data/anomalies/README.md) · [Processed](data/processed/README.md) |
| Understand architectures | [Models](models/README.md) |
| Inspect findings | [Results](results/README.md) |
| Other project resources | [Experiments](experiments/README.md) · [Documentation](docs/README.md) · [References](references/README.md) |

## Research questions

1. Do existing physics-informed detectors enforce physical laws, or primarily exploit statistical representations?
2. Which electrical constraints and representations improve discrimination, and under what uncertainty and operating conditions?
3. When are legitimate and physically consistent anomalous measurements indistinguishable?
4. What are the respective contributions of mathematical, neural and predictive physical references?
5. What additional trusted information is necessary, and how can complexity be minimized without sacrificing useful capabilities?

## Historical research

The [CAPIN investigation](research/CAPIN/README.md) includes a reproduction of the original architecture, neural/tree ablations, electrical feature tests, topology-aware checks, and external IEEE14 classification and replay experiments. Known-answer three-bus tests distinguished physical proxies from actual conservation equations. The external dataset contained approximately 500,000 observations; its protocol differs from the current synthetic dataset. Independent trusted-measurement experiments are preserved locally pending release review. LUMINA/ACOPF security remains a research direction; no LUMINA implementation is included here.

## Current architectures

| Model | Approach | Status |
|---|---|---|
| M1 | Supervised statistical classifier | Evaluated |
| M2 | Normal-only autoencoder | Evaluated |
| M3-A | Nonlinear physical state estimation | Investigated; solver not qualified |
| M3-B | Fixed-reference AC consistency projection | Evaluated |
| M4-A | Adaptive mathematical reference library | Evaluated |
| M4-B | Neural encoder with explicit AC decoder and residual projection | Evaluated |
| M4-C | History-based prediction with explicit physical consistency scoring | Evaluated |

## Selected findings

Historical CAPIN ablation: full and tree-only AUROC were both 0.9753 to reported precision; neural-only AUROC was 0.7146 ([results](research/CAPIN/results/full_capin_run/ablation.csv)). In external IEEE14, the adapted CAPIN ensemble detected 0.288% of replay observations despite strong performance on other behaviors ([summary](research/CAPIN/results/ieee14_capin_organized/capin_ieee14_20261120_152730/RESULTS_SUMMARY.md)). These are distinct experiments, not directly comparable with M4.

Notebook 09D compares final-snapshot scores on six additional simulated development trajectories (1,502 eligible windows). At zero background noise and 0.05 MW additional synthetic corruption, the physical rules below achieve AUROC 1.0 and recall 100% under frozen calibration. This is not a security guarantee.

| Rule | False-positive rate |
|---|---:|
| Fixed physical | 7.99% |
| M4-A Euclidean | 2.46% |
| M4-A shared covariance | 1.86% |
| M4-B shared covariance | 4.77% |
| M4-C shared covariance | 5.59% |

At 0.05 MW heterogeneous background noise, M4-A shared covariance has 100% false-positive rate with frozen nominal calibration. Under condition-specific calibration (including covariance estimation using representative benign data), AUROC is 0.7907, recall 37.84%, and FPR 4.84%. Calibration generalization remains unresolved. See the [09D reproduction summary](results/09D_M4_comparison/reproduction/noise_summary.csv) and [results guide](results/README.md).

## Roadmap

| Notebook | Investigation | Status |
|---|---|---|
| 01–04 | Generation, validation, anomaly construction and qualification | Completed |
| 05–05B | Supervised baseline and diagnostics | Completed |
| 06 | Normal-only learning | Completed |
| 07A–07C | Observability, nonlinear solver experiments, non-iterative projection | Investigated / evaluated |
| 08–08B | Baseline comparison and physical robustness | Completed |
| 09A–09A2 | Adaptive mathematical detector | Completed |
| 09B–09B2 | Neural reconstruction and residual decomposition | Completed |
| 09C–09C2 | Predictive physics and temporal consistency | Completed |
| 09D | Matched architecture comparison | Completed |
| 10 | Architectural ablation | Paused |
| 11 | Extended anomaly evaluation | Planned |
| 12+ | Controlled adversarial evaluation and mitigation | Planned |

See the [complete notebook index](notebooks/README.md) for exact filenames, input archives and outputs.

## Repository layout and reproducibility

- [notebooks/](notebooks/): executable, numbered experiments; CPU Colab is the primary workflow.
- [models/](models/) and [results/](results/): saved artifacts and evaluated metrics.
- [data/](data/): simulated datasets, qualification and versioned archives.
- [research/](research/): historical experiments with distinct protocols.
- [experiments/](experiments/), [docs/](docs/), [src/](src/), [tests/](tests/), [figures/](figures/), [presentation/](presentation/) and [references/](references/): organizational areas, some currently placeholders.

Use the exact input ZIPs and recorded source hashes. Run notebooks in clean runtimes, retain original exports, and save reproductions separately. Dependencies vary by experiment; see [environment guidance](notebooks/README.md#execution-and-environment). Third-party source and external datasets must be obtained separately subject to their licenses. Some historical artifacts remain local pending publication review.

## Research boundaries

Current M1–M4 experiments concern synthetic measurement-quality anomalies and electrical consistency, not validated attacks. Trajectory 4 remains reserved and unscored. Trajectories 100–105 are additional development data, not a final test set. Overlapping windows, a fixed simulated grid and repeated development use limit inference. Local physical consistency does not establish legitimate intent, full nonlinear feasibility, or certified robustness. This is an academic research repository, not an operational security system or official STRATOS deliverable.

## Author

Luis Hernandez — Electrical and Computer Engineering, University of Hawaii at Manoa.
