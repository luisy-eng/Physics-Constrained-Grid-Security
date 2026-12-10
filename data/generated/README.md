# Original IEEE14 generated measurements

Source: [Notebook 01](../../notebooks/01_IEEE14_Data_Generation.ipynb), qualification: [Notebook 02](../../notebooks/02_IEEE14_Data_Validation.ipynb). The original archive is [ieee14_generated.zip](../archives/ieee14_generated.zip). Five demand trajectories (0–4), 5-minute interval, four observations per window (15 minutes from first to last). Clean simulated steady-state data; no injected noise or attacks.

| Method | Accepted snapshots | Complete windows | Usage |
|---|---:|---:|---|
| ACPF | 1,440 | 1,425 | Physical reference; configured operational limits violated |
| ACOPF | 1,375 | 1,303 | Primary clean baseline, accepted by implemented checks |

For each method, `IEEE14_<method>_measurements.csv` contains 132 electrical features plus trajectory ID and timestamp; `*_snapshots.csv` contains 33 MW channels per accepted state; `*_ground_truth.csv` contains physical reference states; `*_validation.csv` records attempt-level checks. Shared files: [feature dictionary](feature_dictionary.csv), [generation configuration](generation_config.json), [generation summary](generation_summary.csv), [benchmark network](benchmark_network.json), [integrity manifest](sha256.json).

Use `(trajectory_id, timestamp)` within a method; include method if combining. Split by trajectory before fitting or normalization; exclude metadata from inputs. Do not interpolate gaps or cross trajectory boundaries. ACPF and ACOPF share demand realizations. Preserve archive provenance. See the [data guide](../README.md) for expansion instructions and limitations.
