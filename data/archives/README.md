# Versioned experimental archives

These ZIPs are the reproducible handoff between numbered notebooks. Use [notebook index](../../notebooks/README.md) for input keys and execution order. Archives include configuration, result tables, checksums and model artifacts as applicable. Preserve original and reproduction archives separately. Do not overwrite originals with a new download or silently rename different contents as equivalent.

| Artifact group | Original ZIP | Reproduction ZIP (where tracked) |
|---|---|---|
| Clean simulation | [ieee14_generated.zip](ieee14_generated.zip) | — |
| Labeled pilot | [ieee14_labeled_pilot_v1.zip](ieee14_labeled_pilot_v1.zip) | — |
| Qualification | [ieee14_anomaly_qualification.zip](ieee14_anomaly_qualification.zip) | — |
| M1 | [ieee14_M1_supervised_v1.zip](ieee14_M1_supervised_v1.zip) | — |
| M1 diagnostics | [ieee14_M1_diagnostics_v1.zip](ieee14_M1_diagnostics_v1.zip) | — |
| M2 | [ieee14_M2_normal_only_v1.zip](ieee14_M2_normal_only_v1.zip) | — |
| Observability | [ieee14_M3_observability_v1.zip](ieee14_M3_observability_v1.zip) | — |
| Solver diagnostics | [ieee14_M3_solver_diagnostics_v1.zip](ieee14_M3_solver_diagnostics_v1.zip) | — |
| M3-B | [ieee14_M3_non_iterative_v1.zip](ieee14_M3_non_iterative_v1.zip) | — |
| Baseline comparison | [ieee14_baseline_comparison_v1.zip](ieee14_baseline_comparison_v1.zip) | [ieee14_baseline_comparison_reproduction_v1.zip](ieee14_baseline_comparison_reproduction_v1.zip) |
| M3 robustness | [ieee14_M3_robustness_v1.zip](ieee14_M3_robustness_v1.zip) | [ieee14_M3_robustness_reproduction_v1.zip](ieee14_M3_robustness_reproduction_v1.zip) |
| M4-A | [ieee14_M4A_exploration_v1.zip](ieee14_M4A_exploration_v1.zip) | [ieee14_M4A_reproduction_v1.zip](ieee14_M4A_reproduction_v1.zip) |
| M4-A extended | [ieee14_M4A_extended_v1.zip](ieee14_M4A_extended_v1.zip) | [ieee14_M4A_extended_reproduction_v1.zip](ieee14_M4A_extended_reproduction_v1.zip) |
| M4-B | [ieee14_M4B_exploration_v1.zip](ieee14_M4B_exploration_v1.zip) | [ieee14_M4B_reproduction_v1.zip](ieee14_M4B_reproduction_v1.zip) |
| M4-B residual | [ieee14_M4B_residual_v1.zip](ieee14_M4B_residual_v1.zip) | — |
| M4-C | [ieee14_M4C_exploration_v1.zip](ieee14_M4C_exploration_v1.zip) | [ieee14_M4C_reproduction_v1.zip](ieee14_M4C_reproduction_v1.zip) |
| M4-C temporal | [ieee14_M4C_temporal_v1.zip](ieee14_M4C_temporal_v1.zip) | [ieee14_M4C_temporal_reproduction_v1.zip](ieee14_M4C_temporal_reproduction_v1.zip) |
| Matched M4 comparison | [ieee14_M4_comparison_v1.zip](ieee14_M4_comparison_v1.zip) | [ieee14_M4_comparison_reproduction_v1.zip](ieee14_M4_comparison_reproduction_v1.zip) |

## Verify and use

From this directory, `unzip -t ieee14_generated.zip` checks ZIP integrity and `shasum -a 256 ieee14_generated.zip` fingerprints the container on macOS. Use the notebook loader to validate the internal `sha256.json` and upstream source linkage. Some notebooks report an observability archive container-hash mismatch despite numerical operator equivalence; retain that warning and exact hashes. Original vs reproduction archives need not be byte-identical. For 09D prefer the 09C2 reproduction archive with new trajectories. See [processed data](../processed/README.md). Never load serialized models from untrusted sources.
