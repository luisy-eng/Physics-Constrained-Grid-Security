# CAPIN historical investigation

## Scope and provenance

Original upstream: [Mmassaoudi-cell/CAPIN](https://github.com/Mmassaoudi-cell/CAPIN), local source snapshot commit `5227799`. The original `capinn.py`, upstream README and architecture image are not redistributed here; obtain them from the original source subject to applicable permissions. The local journal club copy had the same SHA-256 as upstream `capinn.py`: `0655e93d77bd09b376901e9f05fd56e249b93d622cdcbccbd14fd840feb1335b`. Historical additions, result tables and graphs were archived from the local research workspace. No upstream license file was identified in the inspected snapshot; public accessibility is not redistribution permission.

## Experimental index

| Investigation | Implementation / guide | Results |
|---|---|---|
| Original architecture and ablation | Upstream source | [Full run](results/full_capin_run/) |
| Feature diagnostics | [Physics tests](test_capin_physics_features.py), [known values](test_capin_known_values.py), [V2](test_capin_physics_v2.py) | [Tests](results/physics_tests/), [V2](results/physics_v2/) |
| Coupled physics | [Demo](capin_coupled_physics_demo.py), [test](test_capin_coupled_physics.py) | [Results](results/coupled_physics/) |
| Real-topology feature investigation | [Guide](CAPIN_Real_Topology_Test_Guide.md), [test](test_capin_real_topology.py) | [Results](results/real_topology/) |
| Three-bus known-answer validation | [Test](test_capin_three_bus.py) | [Original interpretation](results/three_bus_physics/README_interpretation.txt) |
| External IEEE14 adaptation | [Guide](IEEE14_CAPIN_Retraining_Guide.md), [script](train_ieee14_capin_adapted.py) | [Retraining](results/ieee14_retrain/), [holdout](results/ieee14_replay_holdout/) |
| Original CAPIN adapted | [Guide](IEEE14_Original_CAPIN_Architecture_Guide.md), [script](train_ieee14_original_capin.py) | [Full CAPIN](results/ieee14_fullcapin/) |
| Organized IEEE14 run | [Guide](IEEE14_CAPIN_Organized_Run_Guide.md), [script](run_ieee14_capin_organized.py) | [Summary](results/ieee14_capin_organized/capin_ieee14_20261120_152730/RESULTS_SUMMARY.md) |
| Replay diagnostics | [Script](diagnose_ieee14_replay.py) | [Results](results/ieee14_replay_diagnostics/) |
| Normal versus replay | [Guide](IEEE14_Normal_vs_Replay_Experiment_Guide.md), [script](ieee14_normal_vs_replay.py) | [Summary](results/ieee14_normal_vs_replay/RESULTS_SUMMARY.md) |
| Longer history | [Guide](IEEE14_Long_History_Replay_Guide.md), [script](ieee14_long_history_replay.py) | [Summary](results/ieee14_long_history_replay/RESULTS_SUMMARY.md) |
| Visualization | [Guide](IEEE14_Graphing_Instructions.md), [script](plot_ieee14_experiments.py) | [Graph index](results/ieee14_all_graphs/RESULTS_GRAPH_INDEX.md) |

## Findings and limitations

The full CAPIN historical run reported AUROC 0.9753, recall 92.84% and FPR 10.92%; tree-only achieved AUROC 0.9753 and neural-only 0.7146 ([ablation](results/full_capin_run/ablation.csv)). Removing physics features reduced AUROC by 0.0025. In a separate feature experiment, original physical features achieved AUROC 0.7203 versus 0.5969 for raw features; adding V2 achieved 0.7588 ([V2 results](results/physics_v2/physics_v2_comparison.csv)). Do not compare these different protocols as identical ablations.

Known-answer resistive three-bus tests showed that current-magnitude sums and dispersion of relay VI products do not generally represent nodal KCL or energy conservation. The hypothetical sensor encodings do not validate the original dataset's channel semantics. The external IEEE14 adapted CAPIN run reported 0.89947 AUROC and only 0.288% replay detection; its as-written constraint normalization uses full-dataset information, a leakage risk. Chronological splitting alone does not demonstrate unseen attack-family generalization. The separate longer-history study found little improvement from 200-step context alone; explicit historical matching improved dataset-specific replay discrimination, but replay ages had been inspected, so this is exploratory. See the original summaries for exact protocols.

## Reproduction prerequisites

Historical scripts were originally executed in a local CAPIN workspace. Read their guides and arguments before running. Restore authorized upstream `capinn.py` and external data separately where required (original relay dataset under `data/`, external IEEE14 under `data_external/IEEE14/IEEE14.csv`). These are not the current project's synthetic data. Keep paths local and outputs separate. Raw datasets, large trained joblib artifacts, logs and per-observation scores were excluded from publication; some historical graphs or summaries can be inspected without rerunning the experiments, but full reproduction requires the missing prerequisites. No new execution is claimed by this documentation.
