# Physics-Constrained Grid Security

## Research Overview

This project investigates the effectiveness and limitations of
physics-informed machine learning for adversarial attack detection
in power-grid systems.

The research evaluates existing detection architectures, examines
their ability to generalize to unseen attacks, and investigates
the potential advantages of explicitly incorporating physical
constraints into neural network architectures.

## Research Questions

1. Do existing physics-informed detection architectures directly
   enforce physical laws or primarily rely on statistical learning?

2. Can physics-derived features improve attack detection and
   generalization to previously unseen attack families?

3. Under what conditions do physically consistent adversarial
   measurements become indistinguishable from normal operation?

4. Can a physics-constrained neural architecture improve robustness
   without relying on an ensemble of statistical classifiers?

5. What additional trusted information is necessary when physical
   consistency alone is insufficient?

## Research Scope

### CAPIN

Analysis of the CAPIN architecture, its implementation, feature
engineering methodology, and ensemble classification approach.

### IEEE 14-Bus System

Evaluation of CAPIN-inspired detection methods using the IEEE
14-bus power system dataset.

Investigated approaches include:

- Raw measurement classification
- Temporal feature engineering
- Physics-derived bus-balance features
- Generalization to unseen attack families
- Replay attack detection
- Dataset interpretation and diagnostic analysis

### Three-Bus System

Controlled experiments investigating the relationship between
physical consistency, measurement corruption, coordinated
attacks, and trusted measurements.

### LUMINA

Investigation of the security implications of machine learning
models used for AC optimal power flow.

### Proposed Physics-Constrained Architecture

Development of a unified neural architecture that incorporates
physical relationships directly into its learning objective,
rather than relying exclusively on engineered features and
ensemble classification.

This component represents ongoing research.

## Experimental Roadmap

| Experiment | Description | Status |
|---|---|---|
| 01 | CAPIN architecture analysis | Documentation pending |
| 02 | IEEE 14-bus baseline | Reproduction pending |
| 03 | Temporal feature engineering | Reproduction pending |
| 04 | Physics-derived features | Reproduction pending |
| 05 | Unseen attack generalization | Reproduction pending |
| 06 | Replay attack investigation | Reproduction pending |
| 07 | Three-bus physics experiments | Reproduction pending |
| 08 | Proposed physics-constrained model | Ongoing research |

## Repository Structure

    docs/           Research documentation
    data/           Dataset documentation and processing
    experiments/    Individual research experiments
    src/            Shared implementation
    results/        Experimental results
    figures/        Research visualizations
    presentation/   Academic presentation
    references/     Bibliography and source material
    tests/          Implementation validation

## Reproducibility

Each experiment will include its methodology, configuration,
execution instructions, evaluation metrics, and limitations.

Dependencies and environment requirements will be documented
as the experimental implementations are added.

## Academic Context

This repository contains an academic research submission
related to ongoing graduate research in electrical and
computer engineering at the University of Hawaii at Manoa.

The repository distinguishes established findings,
reproduced experimental results, and proposed future work.

## Author

Luis Hernandez
University of Hawaii at Manoa
Electrical and Computer Engineering

