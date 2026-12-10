#!/usr/bin/env python3
"""Deterministic, dataset-free sanity checks of CAPIN physics feature calculations.

Run in the same directory as the original capinn.py:
    python test_capin_known_values.py

No real dataset or model training is required. The expected answers below are
calculated independently from the defined toy measurements.
"""

import math
import sys

import pandas as pd

try:
    from capinn import build_physics_features, EPS
except ImportError as exc:
    sys.exit("Cannot import capinn.py. Place this script beside capinn.py and activate .venv.\n" + str(exc))

passed = 0
failed = 0


def check(label, actual, expected, tolerance=1e-7):
    """Show expected and actual values; count passes/failures."""
    global passed, failed
    good = math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)
    mark = "PASS" if good else "FAIL"
    print(f"[{mark}] {label:35s} expected={expected:.8g} actual={float(actual):.8g}")
    passed += good
    failed += not good


print("\nCAPIN PHYSICS: KNOWN-ANSWER TESTS")
print("These tests check the actual build_physics_features() function.\n")

# TEST A: The simplest case. The second observation deliberately violates Ohm's law.
raw = pd.DataFrame([
    {"R1-PM1:V": 10., "R1-PM4:I": 2., "R1-PA:Z": 5.},
    {"R1-PM1:V": 12., "R1-PM4:I": 2., "R1-PA:Z": 5.},
])
physics, constraints = build_physics_features(raw)
check("Ohm: 10 V = 2 A x 5 ohm", physics.loc[0, "R1_ohm_error"], 0.)
check("Ohm: 12 V != 2 A x 5 ohm", physics.loc[1, "R1_ohm_error"], 2. / (12. + EPS))
check("Ohm: aggregated constraint", constraints.loc[1, "ohm_law_consistency"], 2. / (12. + EPS))
check("Voltage-current product: 10 x 2", physics.loc[0, "R1_P1"], 20.)
check("Voltage-current product: 12 x 2", physics.loc[1, "R1_P1"], 24.)

# TEST B: Two relays, two frequencies, two ROCOF readings, log and protection status.
# These inputs are chosen to make the independent expected answers easy to verify.
raw = pd.DataFrame([
    {
        "R1-PM1:V": 10., "R1-PM2:V": 20.,
        "R1-PM4:I": 2., "R1-PM5:I": 4., "R1-PA:Z": 5.,
        "R2-PM1:V": 10., "R2-PM4:I": 2., "R2-PA:Z": 5.,
        "R1-PM1:F": 60.0, "R2-PM1:F": 59.8,
        "R1-PM1:DF": -0.02, "R2-PM1:DF": 0.05,
        "relay_log": 1., "R1-PA:S": 0.,
    },
    {
        "R1-PM1:V": 12., "R1-PM2:V": 20.,
        "R1-PM4:I": 2., "R1-PM5:I": 4., "R1-PA:Z": 5.,
        "R2-PM1:V": 10., "R2-PM4:I": 2., "R2-PA:Z": 5.,
        "R1-PM1:F": 60.0, "R2-PM1:F": 60.0,
        "R1-PM1:DF": 0., "R2-PM1:DF": 0.,
        "relay_log": 0., "R1-PA:S": 0.,
    },
])
f, c = build_physics_features(raw)

print("\n--- Frequency and rate of frequency change ---")
check("Frequency mean (60.0 and 59.8)", f.loc[0, "freq_mean"], 59.9)
check("Frequency range (60.0 - 59.8)", f.loc[0, "freq_range"], 0.2)
check("Frequency nominal error (60 Hz)", f.loc[0, "freq_nominal_error"], 0.1)
check("Frequency sample standard deviation", f.loc[0, "freq_std"], math.sqrt(0.02))
check("Frequency stability constraint", c.loc[0, "frequency_stability"], 0.2)
check("Abs(DF) mean", f.loc[0, "df_abs_mean"], 0.035)
check("Abs(DF) maximum", f.loc[0, "df_abs_max"], 0.05)
check("Frequency derivative constraint", c.loc[0, "frequency_derivative"], 0.05)

print("\n--- Voltage/current statistics ---")
vmean = 40. / 3.                       # 10 V, 20 V, 10 V
vstd = math.sqrt(100. / 3.)           # sample standard deviation, ddof=1
imean = 8. / 3.                       # 2 A, 4 A, 2 A
istd = math.sqrt(4. / 3.)
check("Voltage mean", f.loc[0, "voltage_mean"], vmean)
check("Voltage std (sample)", f.loc[0, "voltage_std"], vstd)
check("Voltage imbalance proxy", f.loc[0, "voltage_imbalance"], vstd / (vmean + EPS))
check("Voltage balance constraint", c.loc[0, "voltage_balance"], vstd / (vmean + EPS))
check("Current mean", f.loc[0, "current_mean"], imean)
check("Current std (sample)", f.loc[0, "current_std"], istd)
check("Current imbalance proxy", f.loc[0, "current_imbalance"], istd / (imean + EPS))
check("Current balance constraint", c.loc[0, "current_balance"], istd / (imean + EPS))

print("\n--- Relay power, Ohm and current-sum proxy ---")
check("Relay 1: V1 x I1", f.loc[0, "R1_P1"], 20.)
check("Relay 1: V2 x I2", f.loc[0, "R1_P2"], 80.)
check("Relay 1: mean(20, 80)", f.loc[0, "R1_power_mean"], 50.)
check("Relay 1: Ohm mean = 0", f.loc[0, "R1_ohm_error"], 0.)
check("Relay 1: KCL proxy (2 + 4)", c.loc[0, "kirchhoff_current"],
      (6. / (6. + EPS) + 2. / (2. + EPS)) / 2.)
check("Inter-relay power dispersion", f.loc[0, "power_balance_error"], math.sqrt(450.) / (35. + EPS))
check("Power balance constraint", c.loc[0, "power_balance"], math.sqrt(450.) / (35. + EPS))
check("Aggregated Ohm residual = 0", c.loc[0, "ohm_law_consistency"], 0.)

print("\n--- Protection/log and cross-domain features ---")
check("Log sum", f.loc[0, "log_sum"], 1.)
check("Log density", f.loc[0, "log_density"], 1. / (1. + EPS))
check("Relay sequence encoding", f.loc[0, "relay_sequence"], 1.)
check("Protection activity is active", c.loc[0, "protection_activity"], 1.)
check("Protection activity is inactive", c.loc[1, "protection_activity"], 0.)
# CAPIN uses dataset-wide average V; two row means are 40/3 and 42/3.
check("Log-voltage *centered* product", f.loc[0, "log_voltage_correlation"], -1. / 3.)
check("Log-current *centered* product", f.loc[0, "log_current_correlation"], 0.)

print("\n--- Physical-validity cautions (not arithmetic test failures) ---")
print("[CAUTION] KCL: using all-positive current magnitudes gives a residual near 1,")
print("          even without evidence of a physical current imbalance.")
print("[CAUTION] AC power: V x I is the apparent-power magnitude for phasor magnitudes;")
print("          active power additionally requires cos(voltage-current angle difference).")
print("          Example: V=10, I=2, angle=60 deg => active P=10, CAPIN V*I=20.")
print("[CAUTION] 'Power balance' is inter-relay dispersion, not nodal power conservation.")
print("[CAUTION] This synthetic test does not verify real dataset channel mapping or units.")
print(f"\nSUMMARY: {passed} PASS, {failed} FAIL")
sys.exit(1 if failed else 0)
