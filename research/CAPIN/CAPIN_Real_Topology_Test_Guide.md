# CAPIN → Real Dataset Cross-Line Consistency Test

## Goal

Compare the existing CAPIN feature engineering with a partial topology-aware extension using the **same 15 MSU/ORNL binary CSV files** and the same scenario-block split. **This is not a direct deployment of the synthetic STRATOS three-bus detector.**

The official MSU/ORNL README specifies two transmission lines: Line 1 connects R1/BR1 to R2/BR2; Line 2 connects R3/BR3 to R4/BR4. The R2 and R3 stations are adjacent to the middle bus in the drawing. This supports the **pairing** but does not supply certified line impedances, per-phase current orientation, breaker positions, meter uncertainty, independent bus injections, or an authenticated sensor.

Source: https://ece.uah.edu/~thm0009/icsdatasets/PowerSystem_Dataset_README.pdf

## What the script tests

* From the **four relays' three-phase voltage and current phasors**, form complex samples using magnitude and phase angle.
* For each of the three phases on each line, fit a training-Natural-only empirical current orientation/scale coefficient `k` for `I_from + k I_to ≈ 0`.
* Fit a training-Natural-only empirical effective series impedance coefficient `Z_eff` for `V_from - V_to ≈ Z_eff I_from`.
* Measure normalized current-end and line-drop deviations on the held-out blocks. These are **candidate cross-relay consistency features**, not verified KCL or Ohm's Law violations.
* Compare Original physics; Original+V2; Original+V2+Coupled; paired-line alone; and combined variants, all with the **same Extra Trees model**.
* Also evaluate an **unsupervised** line-consistency score with its threshold calibrated on training-Natural rows.

## Install on the Mac

The CAPIN directory should already contain:

- `capinn.py`
- `test_capin_physics_v2.py`
- `test_capin_coupled_physics.py`
- `data/data1.csv` ... `data/data15.csv`

Move `test_capin_real_topology.py` from Downloads to your project:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
mv ~/Downloads/test_capin_real_topology.py ./
python test_capin_real_topology.py --self-test
```

The self-test should finish with `SELF-TEST PASSED`. It uses only synthetic 2-line/3-bus measurements and **does not estimate performance on the real dataset**.

Then:

```bash
mkdir -p ./results/real_topology
python -u test_capin_real_topology.py \
  --data_dir ./data \
  --seed 2026 \
  --out_dir ./results/real_topology \
  2>&1 | tee ./results/real_topology/terminal_log.txt
```

Show results:

```bash
python - <<'PY'
import pandas as pd
p = 'results/real_topology/real_topology_comparison.csv'
df = pd.read_csv(p)
cols = ['configuration','n_features','test_accuracy','test_balanced_accuracy',
        'test_roc_auc','test_fpr','test_recall','test_fp','test_fn']
print(df[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
PY
```

## What to share for interpretation

1. `results/real_topology/real_topology_comparison.csv`
2. `results/real_topology/line_residual_diagnostics.csv`
3. `results/real_topology/fitted_line_parameters.csv`
4. `results/real_topology/experiment_manifest.json`

## Interpretation cautions

1. **The real testbed is two lines in a 3-bus chain, not the synthetic triangular network.** Without an independent injection measurement, verified breaker states, and certified line impedances, a literal KCL/KVL/Ohm-power loss detector cannot be validated from these 128 fields alone.
2. The calibration class `Natural` includes disturbances and line maintenance, not exclusively steady-state normal operations. Fitted `Z_eff` and `k` are model estimates, not ground-truth physical constants.
3. The data were randomly sampled from larger acquisition data. Confirm row-level synchronization and phase convention before claiming the cross-relay residual is physics accurate.
4. Using learned current transfer and learned impedance can also learn nonphysical statistical relations. Verify fitted values and residual distributions; if they are not physically plausible, don't label them physical laws.
5. No `trusted reference` is available in the dataset. The prior 100% detection of coordinated changes in the synthetic case depended on a separate secure sensor and must **not** be transferred to this evaluation.
6. The previously held-out blocks (`data6`, `data8`, `data9`) have been evaluated repeatedly. Treat any new gains on them as **exploratory**. Future claims require additional independently held-out scenarios or an entirely different dataset.
7. This script imports `capinn.py` but does not modify it, and uses Extra Trees on engineered features. It does **not** run the original CAPIN ensemble or its trained weights.

## Next step if results are promising

Obtain certified line impedances, voltage/current base units and conventions, breaker statuses, and bus injection/load measurements from testbed documentation or a compatible simulator. Then evaluate actual AC state-estimation residuals `z-h(x)`, KCL, line Ohm relationships, and protected independent measurements.
