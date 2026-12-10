# IEEE 14-Bus Synthetic Dataset

**Version:** 1.0 (pilot baseline)  
**Status:** Qualified for controlled synthetic experiments; empirical realism not certified.

The original generated dataset contains attack-free, noise-free electrical measurements from the IEEE 14-bus benchmark using pandapower. This directory also contains separately labeled synthetic measurement-quality anomalies, additional development trajectories and experiment archives. The original clean dataset has no attack labels or corruption. The labeled pilot is not a validated cyberattack dataset.

## 1. Directory organization

```text
data/
├── README.md
├── archives/       # Original generated ZIP archives
├── generated/      # Extracted, unmodified simulation outputs
├── validated/      # Qualified dataset copies or versioned releases (if needed)
├── raw/            # Reserved for external source data
└── processed/      # Reserved for derived or transformed data
```

The current archive is `archives/ieee14_generated.zip`. Its files are directly inside the ZIP (no enclosing directory). Depending on the extraction command, the current CSV files may be directly in `generated/`. For future releases, use a separate versioned subdirectory to avoid overwriting the pilot dataset. Local data directories may be excluded from Git while notebook source and documentation remain tracked.

## 2. Data generation

Generation is implemented in [01_IEEE14_Data_Generation.ipynb](../notebooks/01_IEEE14_Data_Generation.ipynb).

Two simulation methods use the same seeded demand trajectories:

- **ACPF (AC Power Flow):** Newton–Raphson power-flow solutions with fixed generator setpoints and without reactive power limit enforcement. Retained as a physical sensitivity/reference dataset; not an operationally feasible normal-operation baseline.
- **ACOPF (AC Optimal Power Flow):** Optimizes dispatch and voltage conditions using the original benchmark costs and configured limits. Only states passing the implemented physical and operational checks are accepted. Recommended as the primary synthetic normal-operation baseline.

| Configuration | Value |
|---|---:|
| Network | IEEE 14-bus (`pandapower case14`) |
| Buses / lines / transformers | 14 / 15 / 5 |
| Master seed | 42 |
| Trajectory IDs | 0–4 |
| Simulated duration per trajectory | 24 hours |
| Sampling interval | 5 minutes |
| Attempted snapshots per trajectory | 288 |
| Window size / stride | 4 observations / 1 observation |
| Measurement channels per snapshot | 33 |
| Features per temporal sample | 132 |
| Maximum windows per trajectory | 285 |

The demand generator combines an illustrative daily load profile with global and individual-load AR(1) variations. The global AR(1) parameters are rho = 0.95 and sigma = 0.02; local parameters are rho = 0.90 and sigma = 0.03. Active and reactive demand are scaled together. Random streams are reproducibly initialized from the master seed and trajectory ID. All trajectories share the same daily profile and synthetic clock; they are not consecutive calendar days.

## 3. Current dataset size

Actual results from `generation_summary.csv`:

| Metric | ACPF | ACOPF | Combined |
|---|---:|---:|---:|
| Daily trajectories per method | 5 | 5 | 10 method-specific runs |
| Attempted snapshots | 1,440 | 1,440 | 2,880 |
| Accepted snapshots | 1,440 | 1,375 | 2,815 |
| Rejected snapshots | 0 | 65 | 65 |
| Complete temporal samples | 1,425 | 1,303 | 2,728 |
| Physical validity (attempts) | 100% | 95.49% | — |
| Operational validity (attempts) | 0% | 95.49% | — |

The two methods share five demand realizations, not ten independent demand realizations. A snapshot is one solved operating state; a sample is a complete four-observation window. Invalid observations are not interpolated or replaced, and windows crossing missing time steps or trajectory boundaries are excluded.

## 4. Measurement schema

Each observation contains 20 signed branch active-power flows and 13 net active-power injections (buses 2–14, excluding the slack bus 1). All measurement features are in MW. Flows use the recorded line from-terminal or transformer HV-terminal reference direction; injections use generation minus consumption, including modeled shunts. Negative values are valid.

Each temporal row contains 134 columns: `trajectory_id`, `timestamp`, and 132 electrical features ordered from oldest (`_t-3`) to newest (`_t-0`). The timestamp is the newest observation. Four observations at five-minute spacing span 15 minutes from first to last. Use `(trajectory_id, timestamp)` as the key within each method; include the method when combining records.

The exact ordered schema is in `feature_dictionary.csv` and `generation_config.json`. The metadata columns are not model inputs.

## 5. Exported files

For each method (`ACPF` and `ACOPF`), the archive contains:

| File pattern | Contents |
|---|---|
| `IEEE14_<method>_measurements.csv` | Complete 132-feature temporal windows |
| `IEEE14_<method>_snapshots.csv` | Individual accepted 33-feature observations |
| `IEEE14_<method>_ground_truth.csv` | Recorded physical states, load scales and branch terminal quantities |
| `IEEE14_<method>_validation.csv` | Attempt-level validation, including rejected states |

Shared files:

| File | Contents |
|---|---|
| `feature_dictionary.csv` | Feature definitions, units and time lags |
| `generation_config.json` | Seeds, demand profile, solver parameters, thresholds and versions |
| `generation_summary.csv` | Actual generation counts and validity rates |
| `benchmark_network.json` | Serialized original benchmark network |
| `sha256.json` | Integrity checksums for exported files |
| `README.md` | Archive-specific documentation |

Preserve the archive's own README and checksums; this repository-level README is separate.

## 6. Reproduce or increase the dataset

1. Open Notebook 01 in Google Colab using a fresh runtime.
2. In **Section 10**, locate the code cell containing `N_TRAJECTORIES = 5`.
3. Change the number of trajectories, for example:

   ```python
   N_TRAJECTORIES = 40
   ```

4. Keep the seed, sampling interval, window size, network and solver settings unchanged for a comparable expansion. Run the notebook from the beginning. Section 13 uses the same `N_TRAJECTORIES` for the final ACOPF run; Section 14 exports both methods.
5. Download the new `ieee14_generated.zip` using the download cell in Section 14.2 (`DOWNLOAD_ARCHIVE = True`). Save it under a new versioned name locally and preserve the original pilot archive. A fresh runtime avoids overwriting previous runtime outputs.
6. Run [02_IEEE14_Data_Validation.ipynb](../notebooks/02_IEEE14_Data_Validation.ipynb) in a fresh runtime with the new archive (rename the upload to `ieee14_generated.zip` for the default loader). Save its qualification report separately for the new release.

### Estimating output size

For T trajectories, each method attempts `288 × T` operating states. The maximum number of complete temporal windows is `285 × T`. The pilot ACOPF yield is `1303 / 5 = 260.6` windows per trajectory; actual future yield may differ.

| Trajectories per method | Attempted states per method | ACPF windows (maximum) | ACOPF windows (estimated) |
|---:|---:|---:|---:|
| 5 | 1,440 | 1,425 | 1,303 (actual) |
| 40 | 11,520 | 11,400 | 10,424 |
| 100 | 28,800 | 28,500 | 26,060 |
| 200 | 57,600 | 57,000 | 52,120 |
| 400 | 115,200 | 114,000 | 104,240 |
| 2,000 | 576,000 | 570,000 | 521,200 |

For a target of N ACOPF windows, an initial estimate is `ceil(N / 260.6)` trajectories. Verify actual output counts after generation; rejected snapshots can eliminate multiple overlapping windows. Increasing the trajectory count with the same seed repeats the original trajectory IDs before adding new ones. Do not append a full expanded run to the pilot without deduplicating keys.

### Large-scale generation

For hundreds or thousands of trajectories, use the optional streaming exporter in **Section 14.1** of Notebook 01 instead of increasing the in-memory run to that size. Leave the regular pilot configuration small and set:

```python
RUN_LARGE_EXPORT = True
LARGE_TRAJECTORIES = 2000
LARGE_METHOD = "ACOPF"
```

The exporter writes separate per-trajectory CSV shards in `ieee14_shards_ACOPF/` and records generation configuration and counts. It starts at trajectory ID 0 and requires a new output directory. Run separately with `LARGE_METHOD = "ACPF"` if required. The current validation notebook expects the standard consolidated two-method archive, not shards; large outputs require a shard-aware validator or consolidation into the expected schema with an updated manifest before qualification. Preserve shard outputs and metadata separately. Do not commit very large generated files to ordinary Git; publish generation code and documentation and use suitable dataset storage when needed.

## 7. Qualification and usage

The pilot validation run reported 73 checks: **64 PASS, 9 REVIEW, 0 FAIL**. The mandatory checks passed. REVIEW findings include operational acceptance, numerical diversity, empirical realism and persistence forecasting. The full independent equipment-limit audit is still outstanding.

| Diagnostic | ACPF | ACOPF |
|---|---:|---:|
| Varying snapshot features | 30 / 33 | 32 / 33 |
| Standardized numerical rank | 28 | 32 |
| Held-out persistence MAE | 0.2857 MW | 0.2079 MW |

Near-constant ACPF channels: `Flow_7_8`, `Inj_7`, `Inj_8`. Near-constant ACOPF channel: `Inj_7`. Preserve all channels for schema consistency. Persistence errors are descriptive and may reflect differing accepted timestamps.

For experiments, use ACOPF as the primary baseline and ACPF as a separate reference. Partition by trajectory before normalization or modeling; fit normalization only on training data. Adjacent windows share three of four observations, so random row splitting can leak information. The pilot split uses trajectory IDs 0–2 for training, 3 for validation and 4 for testing. Keep matched demand trajectories in the same partition across both methods.

## 8. Reproducibility and limitations

The pilot export records Python 3.13.18, numpy 2.4.6, pandas 2.2.3 and pandapower 3.2.2. Consult `generation_config.json` for the exact configuration. The ACPF power-balance tolerance is 1e-6 MW; ACOPF uses 1e-4 MW for system balance and 1e-4 MVA for nodal mismatch. The operational comparison tolerance remains 1e-6 in the corresponding quantity's units. These are numerical tolerances, not changes to equipment limits.

- Synthetic demand is not calibrated against real utility measurements.
- ACPF accepted states violate configured voltage limits; physical consistency does not imply operational feasibility.
- ACOPF acceptance means passing the modeled steady-state checks, not independent certification of every equipment constraint. The optimizer permits active generation according to configured bounds, including units originally dispatched at zero active power.
- Fixed topology and a shared daily demand profile limit scenario diversity. More rows do not automatically improve realism or generalization.
- Generator ramping, transient dynamics, contingencies and measurement noise are outside the current scope.

The current pilot is sufficient for implementation, debugging and controlled proof-of-concept experiments. Increase trajectory count only when additional experimental coverage is needed, and requalify each new dataset release.

## 9. Later dataset releases and evaluation partitions

The original pilot sections above describe Notebook 01 and its original qualification. Later experiments do not overwrite that pilot. See [generated data](generated/README.md), [labeled anomaly data](anomalies/README.md), [independent development data](processed/README.md) and [archive inventory](archives/README.md).

| Trajectory IDs | Original baseline | M4 development |
|---|---|---|
| 0–1 | Training | Fit |
| 2 | Training | Calibration |
| 3 | Validation | Development |
| 4 | Reserved test | Reserved test (unscored) |
| 100–105 | Not present | Additional development (09C2/09D) |

Notebook 09C2 generated six additional trajectories on the same simulated grid, with 1,616 accepted snapshots; 09D used 1,502 complete four-observation windows. These are development data, not an independent final test. The M4 split and scoring horizon are specified per notebook; do not assume all M3/M4 configurations score the same number of observations. See [notebook index](../notebooks/README.md).

The anomaly pilot contains 1,303 clean windows and two paired variants per clean window (3,909 rows total); the original label split remains part of its provenance. Later controlled noise studies are separate experiments, not additional rows of that pilot. Some source ZIP hashes differ between original and reproduction environments; preserve and report the exact source hashes and numerical operator checks rather than treating different archives as byte-identical.
