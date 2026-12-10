#!/usr/bin/env python3
"""Stage 2: test CAPIN's physics proxies against a solved 3-bus RESISTIVE network.

Run beside the original capinn.py:
    python test_capin_three_bus.py --out_dir ./results/three_bus_physics

Requires: CAPIN's existing pandas/numpy/scipy/sklearn environment; no dataset or
model training. Never modifies capinn.py.

Network (DC resistive toy circuit; NOT an AC power-flow validation):
    Bus 1 ---- R12=2 ohm ---- Bus 2 ---- R23=2 ohm ---- Bus 3
       +-------------------------------- R13=4 ohm --------+
    V1=10 V, V2=6 V, V3=2 V
    Oriented branch currents I12=2 A, I23=2 A, I13=2 A
    Known net external injected currents J=[+4, 0, -4] A.

Two sensor interpretations are compared:
  1. branch_drop: R#-PM1:V contains the voltage *difference across* a branch.
  2. bus_voltage: R#-PM1:V contains the sending-end bus voltage magnitude.
The REAL dataset's PM/PA channel semantics require independent verification.
R#-PA:Z is deliberately assigned the physical branch R for this toy experiment.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from capinn import build_physics_features
except ImportError as exc:
    sys.exit(
        "Cannot import capinn.py. Put this test in the same folder as capinn.py "
        "and activate the CAPIN Python environment.\n" + str(exc)
    )

R = np.array([2.0, 2.0, 4.0])  # 1->2, 2->3, 1->3, ohms
FROM = np.array([0, 1, 0], dtype=int)
TO = np.array([1, 2, 2], dtype=int)
# For oriented branches, B @ I gives net current flowing OUT of each bus.
INCIDENCE = np.array([[1, 0, 1], [-1, 1, 0], [0, -1, -1]], dtype=float)


@dataclass(frozen=True)
class Case:
    name: str
    bus_volts: tuple[float, float, float]
    measured_branch_amps: tuple[float, float, float]
    independently_measured_injections: tuple[float, float, float]
    description: str


CASES = [
    Case(
        "valid_baseline", (10, 6, 2), (2, 2, 2), (4, 0, -4),
        "Ohm, KCL and real power conservation all satisfied",
    ),
    Case(
        "corrupted_I12", (10, 6, 2), (3, 2, 2), (4, 0, -4),
        "I12 changed from 2 to 3 A; bus voltages and injections held fixed",
    ),
    Case(
        "valid_common_shift", (15, 11, 7), (2, 2, 2), (4, 0, -4),
        "All bus voltages shifted by +5 V; branch drops unchanged",
    ),
]


def independent_physics(case: Case) -> dict[str, float]:
    """Calculate reference physical residuals without invoking CAPIN."""
    v = np.array(case.bus_volts, dtype=float)
    i = np.array(case.measured_branch_amps, dtype=float)
    injected = np.array(case.independently_measured_injections, dtype=float)
    drops = v[FROM] - v[TO]  # signed voltage differences in branch orientation
    ohm_volts = drops - (i * R)  # each branch must be V_from - V_to = I R
    kcl_amps = INCIDENCE @ i - injected  # each bus must satisfy B I = J
    injected_power_w = float(np.dot(v, injected))
    resistive_losses_w = float(np.sum(i * i * R))
    return {
        "true_ohm_max_abs_V": float(np.max(np.abs(ohm_volts))),
        "true_kcl_max_abs_A": float(np.max(np.abs(kcl_amps))),
        "true_power_error_abs_W": abs(injected_power_w - resistive_losses_w),
        "injected_power_W": injected_power_w,
        "branch_losses_W": resistive_losses_w,
        "true_physically_consistent": bool(
            np.allclose(ohm_volts, 0, atol=1e-10)
            and np.allclose(kcl_amps, 0, atol=1e-10)
            and math.isclose(injected_power_w, resistive_losses_w, abs_tol=1e-10)
        ),
    }


def capin_row(case: Case, sensor_mode: str) -> dict[str, float]:
    """Map branch sensors into CAPIN's column NAMES under a stated assumption.

    CAPIN never receives the network incidence matrix or external injections.
    V and I columns are synthetic branch channels; not claims about the real CSV.
    """
    v = np.array(case.bus_volts, dtype=float)
    i = np.array(case.measured_branch_amps, dtype=float)
    out = {}
    for relay, (src, dst, resistance, amps) in enumerate(zip(FROM, TO, R, i), 1):
        sensor_v = abs(v[src] - v[dst]) if sensor_mode == "branch_drop" else abs(v[src])
        out[f"R{relay}-PM1:V"] = float(sensor_v)
        out[f"R{relay}-PM4:I"] = float(abs(amps))
        out[f"R{relay}-PA:Z"] = float(resistance)
    return out


def run_suite(mode: str) -> list[dict[str, object]]:
    # Call CAPIN once per sensor interpretation; each row is a synthetic state.
    inputs = pd.DataFrame([capin_row(c, mode) for c in CASES])
    _features, constraints = build_physics_features(inputs)
    rows = []
    for j, case in enumerate(CASES):
        ref = independent_physics(case)
        rows.append({
            "sensor_mode": mode,
            "scenario": case.name,
            "description": case.description,
            **ref,
            "capin_kcl_proxy": float(constraints.loc[j, "kirchhoff_current"]),
            "capin_ohm_proxy": float(constraints.loc[j, "ohm_law_consistency"]),
            "capin_power_dispersion": float(constraints.loc[j, "power_balance"]),
        })
    return rows


def print_table(rows: list[dict[str, object]], mode: str) -> None:
    print(f"\n===== SENSOR INTERPRETATION: {mode} =====")
    print("True KCL/Ohm/Power are independent reference residuals.")
    print("CAPIN outputs are three DIFFERENT proxies, not equivalent quantities.\n")
    print(
        f"{'Case':22} {'Real KCL A':>10} {'Real Ohm V':>11} "
        f"{'Real Power W':>12} {'CAPIN KCL':>10} {'CAPIN Ohm':>11} {'CAPIN Power':>12}"
    )
    print("-" * 100)
    for row in rows:
        print(
            f"{str(row['scenario']):22} "
            f"{row['true_kcl_max_abs_A']:10.4f} "
            f"{row['true_ohm_max_abs_V']:11.4f} "
            f"{row['true_power_error_abs_W']:12.4f} "
            f"{row['capin_kcl_proxy']:10.4f} "
            f"{row['capin_ohm_proxy']:11.4f} "
            f"{row['capin_power_dispersion']:12.4f}"
        )


def verify_expected_behavior(by_mode: dict[str, list[dict[str, object]]]) -> list[str]:
    # Reference expectations are exactly solvable from the circuit.
    for mode, rows in by_mode.items():
        base, tampered, shifted = rows
        for case in (base, shifted):
            assert case["true_physically_consistent"], (mode, case)
            assert math.isclose(case["true_kcl_max_abs_A"], 0, abs_tol=1e-9)
            assert math.isclose(case["true_ohm_max_abs_V"], 0, abs_tol=1e-9)
            assert math.isclose(case["true_power_error_abs_W"], 0, abs_tol=1e-9)
        assert not tampered["true_physically_consistent"]
        assert math.isclose(tampered["true_kcl_max_abs_A"], 1, abs_tol=1e-9)
        assert math.isclose(tampered["true_ohm_max_abs_V"], 2, abs_tol=1e-9)
        assert math.isclose(tampered["true_power_error_abs_W"], 10, abs_tol=1e-9)
        assert math.isclose(base["injected_power_W"], 32, abs_tol=1e-9)
        assert math.isclose(base["branch_losses_W"], 32, abs_tol=1e-9)

    drop_base, drop_bad, drop_shift = by_mode["branch_drop"]
    bus_base, bus_bad, bus_shift = by_mode["bus_voltage"]
    assert math.isclose(drop_base["capin_ohm_proxy"], 0, abs_tol=1e-9)
    assert drop_bad["capin_ohm_proxy"] > drop_base["capin_ohm_proxy"]
    assert math.isclose(drop_shift["capin_ohm_proxy"], 0, abs_tol=1e-9)

    # These statements are intentional counterexamples, not test failures.
    assert all(row["capin_kcl_proxy"] > 0.99999 for rows in by_mode.values() for row in rows)
    assert drop_base["capin_power_dispersion"] > 0  # physically valid, but proxy is positive
    assert drop_bad["capin_power_dispersion"] < drop_base["capin_power_dispersion"]
    assert bus_base["capin_ohm_proxy"] > 0  # valid state looks inconsistent under bus-V encoding
    assert bus_bad["capin_ohm_proxy"] < bus_base["capin_ohm_proxy"]
    assert bus_shift["capin_ohm_proxy"] > bus_base["capin_ohm_proxy"]

    return [
        "REFERENCE PASS: baseline and +5 V common shift satisfy all three physical laws.",
        "REFERENCE PASS: I12=3 A creates 1 A KCL, 2 V Ohm, and 10 W power errors.",
        "CAPIN: current-sum KCL proxy remains ~1.0000 for valid AND corrupted readings.",
        "CAPIN: branch-drop interpretation gives zero Ohm proxy on the valid network.",
        "CAPIN: a valid network still has a nonzero 'power balance' dispersion proxy.",
        "CAPIN: in this example, power dispersion DECREASES when I12 is corrupted.",
        "CAPIN: using bus voltage instead of branch drop gives nonzero Ohm residual even when valid.",
        "CAPIN: under bus-voltage encoding the Ohm proxy DECREASES when I12 is corrupted.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", default="./results/three_bus_physics",
                        help="Folder to save numeric results and report")
    args = parser.parse_args()

    print("CAPIN Stage 2 — PHYSICAL-LAW VERIFICATION ON A SOLVED THREE-BUS CIRCUIT")
    print("Network: R12=2 ohm, R23=2 ohm, R13=4 ohm")
    print("Baseline: V=[10,6,2] V; oriented I=[2,2,2] A; J=[4,0,-4] A")
    print("Independent reference: branch Ohm's law, signed nodal KCL, power conservation.")

    by_mode = {
        mode: run_suite(mode) for mode in ("branch_drop", "bus_voltage")
    }
    for mode, rows in by_mode.items():
        print_table(rows, mode)

    observations = verify_expected_behavior(by_mode)
    print("\n===== CHECKS AND OBSERVATIONS =====")
    for item in observations:
        print("[OK]", item)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = [item for rows in by_mode.values() for item in rows]
    csv_path = out / "three_bus_physical_validation.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    report = """CAPIN Stage 2 — Notes and interpretation

Solved resistive circuit:
  R12=2 ohm, R23=2 ohm, R13=4 ohm
  Bus potentials: [10, 6, 2] V
  Branch currents (orientation 1->2, 2->3, 1->3): [2, 2, 2] A
  External injections (positive into network): [4, 0, -4] A
  Branch losses = 8 + 8 + 16 = 32 W
  Source power = 10*4 + 6*0 + 2*(-4) = 32 W

Deliberate violation: measured I12=3 A but all bus potentials,
other branch currents, and injections remain unchanged.
  True max KCL mismatch = 1 A
  True max branch Ohm mismatch = 2 V
  True absolute power mismatch = 10 W

The CAPIN outputs have different mathematical meanings:
  CAPIN's 'kirchhoff_current' is magnitude current sum / sum magnitudes,
  computed WITHIN each relay, with no incidence matrix or injection vector.
  CAPIN's 'power_balance' is dispersion of relay VI products, NOT a
  physical conservation-of-energy residual.
  CAPIN's Ohm formula uses |V|-|I||Z|; it can be physically appropriate
  for a verified voltage-drop/current/impedance channel relationship.

Critical: The two sensor interpretations in this test are HYPOTHETICAL.
  'branch_drop': synthetic R#-PM1:V is |Vfrom - Vto| for each branch.
  'bus_voltage': synthetic R#-PM1:V is the sending-end voltage magnitude.
  The original dataset's PM and PA measurements may have different
  semantics. This does NOT validate the source dataset channel mappings,
  and it is NOT a simulation of an actual three-phase AC power grid.

This is not a trained intrusion-detection accuracy experiment. It checks
whether particular engineered feature values correspond to the physical
laws under explicit controlled assumptions.
"""
    notes_path = out / "README_interpretation.txt"
    notes_path.write_text(report + "\nObservations:\n" + "\n".join(observations) + "\n")
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved interpretation: {notes_path}")
    print("\nDone. The reference checks passed; nonzero CAPIN proxy values on valid states")
    print("are findings about the chosen calculation/encoding, NOT Python errors.")


if __name__ == "__main__":
    main()
