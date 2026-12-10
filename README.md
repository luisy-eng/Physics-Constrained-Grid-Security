# Physics-Constrained Grid Security

## Research Overview

This repository investigates the effectiveness, limitations, and design of physics-constrained artificial intelligence for power-system security.

The broader research objective is to understand how physical laws, statistical uncertainty, temporal information, and trusted measurements can contribute to reliable anomaly detection, adversarial robustness, and measurement mitigation in scientific and energy systems.

The research is independently developed and informed by broader STRATOS research objectives.

## Research Objectives

1. Understand the limitations of existing physics-informed detection architectures.
2. Distinguish physics-derived statistical features from explicit physical constraints.
3. Develop independent mathematical, neural, and predictive physical architectures.
4. Investigate the fundamental limitations of physical consistency and temporal information.
5. Characterize robustness under measurement uncertainty and changing operating conditions.
6. Determine the additional information necessary for reliable adversarial detection and mitigation.
7. Minimize architectural complexity and computational requirements without sacrificing meaningful security capabilities.

## Historical Research

### CAPIN Architecture Investigation

Analysis and experimental evaluation of the Constraint-Aware Physics-Informed Neural Network (CAPIN).

Original implementation: https://github.com/Mmassaoudi-cell/CAPIN

Historical investigations include:

- Original architecture reproduction.
- Neural versus tree-based classifier ablation.
- Physics feature analysis.
- Constraint weighting.
- AC-derived electrical features.
- Coupled physical relationships.
- Topology-aware measurement relationships.

The original experimental results indicated that the tree branch dominated classification performance in the evaluated CAPIN configuration.

### External IEEE 14-Bus Research

Historical experiments using an external dataset containing approximately 500,000 observations.

Investigations include:

- CAPIN adaptation and retraining.
- Raw and physics-derived measurement representations.
- Temporal feature engineering.
- Held-out attack-family evaluation.
- Replay detection.
- Extended historical-context experiments.

Increasing historical window length alone did not meaningfully improve replay discrimination. Explicit historical matching provided additional information under the evaluated dataset conditions.

### Three-Bus Physical Validation

Controlled synthetic electrical experiments investigating:

- Kirchhoff's current law.
- Ohm's law.
- Power conservation.
- Physical measurement consistency.
- Limitations of engineered physical proxies.
- The contribution of independent trusted measurements.

These experiments motivated the transition toward explicit topology-aware physical modeling.

## Current Physics-Constrained Architecture Research

The current research develops independent architectures using simulated IEEE 14-bus electrical operating conditions.

| Model | Architecture                            | Status       |
| ----- | --------------------------------------- | ------------ |
| M1    | Supervised statistical classification   | Evaluated    |
| M2    | Normal-only autoencoder                 | Evaluated    |
| M3-A  | Nonlinear physical state estimation     | Investigated |
| M3-B  | Non-iterative physical projection       | Evaluated    |
| M4-A  | Adaptive mathematical physical detector | Evaluated    |
| M4-B  | Physics-constrained neural detector     | Evaluated    |
| M4-C  | Predictive physical detector            | Evaluated    |

The M4 architectures are evaluated independently rather than combined into an ensemble.

## Experimental Roadmap

| Notebook | Investigation                                    | Status       |
| -------- | ------------------------------------------------ | ------------ |
| 01       | IEEE14 data generation                           | Completed    |
| 02       | Data validation                                  | Completed    |
| 03       | Measurement anomaly generation                   | Completed    |
| 04       | Anomaly qualification                            | Completed    |
| 05–05B   | Supervised baseline and diagnostics              | Completed    |
| 06       | Normal-only learning                             | Completed    |
| 07A      | Physical observability                           | Completed    |
| 07B      | Nonlinear physical state estimation              | Investigated |
| 07C      | Non-iterative physical projection                | Completed    |
| 08       | Baseline comparison                              | Completed    |
| 08B      | Physical detector robustness                     | Completed    |
| 09A–09A2 | Adaptive mathematical architecture               | Completed    |
| 09B–09B2 | Physics-constrained neural architecture          | Completed    |
| 09C–09C2 | Predictive physics architecture                  | Completed    |
| 09D      | Matched architectural comparison                 | Completed    |
| 10       | Architectural ablation studies                   | Paused       |
| 11       | Extended anomaly evaluation                      | Planned      |
| 12+      | Controlled adversarial evaluation and mitigation | Planned      |

## Selected Preliminary Findings

- Physics-derived features can improve statistical discrimination, but they do not necessarily enforce physical laws.
- Explicit physical projection provides useful information for identifying inconsistent measurements.
- Adaptive physical references can reduce false-positive rates.
- Covariance-aware scoring can improve discrimination under heterogeneous measurement uncertainty.
- Increased neural complexity does not inherently improve physical anomaly detection.
- Temporal prediction errors can be sensitive to legitimate electrical operating changes.
- Physical consistency alone cannot establish whether an observation is legitimate or malicious.
- Independent trusted information may be necessary to resolve otherwise indistinguishable conditions.
- Calibration robustness under changing measurement uncertainty remains an unresolved challenge.

These findings are specific to the respective experimental conditions and are not claims of operational security or certified robustness.

## Repository Structure

```text
Physics-Constrained-Grid-Security/
├── notebooks/       Current numbered experiments
├── models/          Model parameters and configurations
├── data/            Generated datasets and experimental archives
├── results/         Current experimental results
├── research/        Historical research materials
│   └── CAPIN/       CAPIN and associated investigations
├── docs/            Research documentation
├── experiments/     Experimental organization
├── src/             Shared implementation
├── tests/           Implementation validation
├── figures/         Research visualizations
├── presentation/    Academic presentation materials
└── references/      Research literature and references
```

Additional historical documentation and research prototypes are maintained locally pending publication review.

## Reproducibility

The current research preserves experimental notebooks, configuration files, model parameters, evaluation results, source fingerprints, and integrity manifests where available.

Historical experiments are retained separately because their datasets, evaluation protocols, and assumptions differ from the current architecture-development experiments.

Third-party source code and externally distributed datasets must be obtained from their original sources, subject to applicable licensing and access requirements.

## Research Boundaries

The current M1–M4 experiments investigate simulated measurement anomalies, electrical consistency, uncertainty, and operating-condition generalization.

Historical attack-classification experiments are distinct from the current anomaly-detection experiments.

The current architectures have not yet undergone controlled adversarial evaluation. The original reserved test trajectory remains unscored.

This repository represents ongoing academic research, not an operational security system or an official STRATOS project deliverable.

## Author

Luis Hernandez

University of Hawaii at Manoa

Electrical and Computer Engineering
