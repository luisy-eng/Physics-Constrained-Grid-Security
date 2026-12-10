#!/usr/bin/env python3
"""Standalone, synthetic 3-bus coupled-physics consistency experiment.

Educational DC resistive circuit. No CAPIN imports or real dataset needed.
The comparison is a proposed feature-engineering diagnostic, not a validation
of the real MSU/ORNL sensor topology or a production anomaly detector.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

# Branch orientations: 1 -> 2, 2 -> 3, and 1 -> 3.
R = {(1, 2): 2.0, (2, 3): 2.0, (1, 3): 4.0}  # ohms


def physics_residuals(voltage, current, injection):
    """Compare independently supplied measurements across physical laws."""
    # Ohm: measured node-voltage difference versus measured current * R.
    ohm_v = {
        f"ohm_{i}{j}_V": (voltage[i] - voltage[j]) - current[i, j] * resistance
        for (i, j), resistance in R.items()
    }
    # KCL: injection into network minus oriented net line-flow from a node.
    calculated_injection = {
        1: current[1, 2] + current[1, 3],
        2: -current[1, 2] + current[2, 3],
        3: -current[1, 3] - current[2, 3],
    }
    kcl_a = {
        f"kcl_bus{bus}_A": injection[bus] - calculated_injection[bus]
        for bus in (1, 2, 3)
    }
    # Loop 1->2->3->1: sum of signed measured branch voltage drops.
    kvl_v = (R[1, 2] * current[1, 2]
             + R[2, 3] * current[2, 3]
             - R[1, 3] * current[1, 3])
    # Source/load power from measured node injections vs measured line loss.
    injection_power_w = sum(voltage[i] * injection[i] for i in (1, 2, 3))
    resistor_loss_w = sum(resistance * current[edge] ** 2
                          for edge, resistance in R.items())
    power_w = injection_power_w - resistor_loss_w
    return {
        **ohm_v,
        **kcl_a,
        "kvl_loop_V": kvl_v,
        "power_balance_W": power_w,
    }


def make_scenarios():
    normal = (
        {1: 10.0, 2: 6.0, 3: 2.0},
        {(1, 2): 2.0, (2, 3): 2.0, (1, 3): 2.0},
        {1: 4.0, 2: 0.0, 3: -4.0},
    )
    # One current measurement is corrupted; all other data remain unchanged.
    isolated = (normal[0].copy(), normal[1].copy(), normal[2].copy())
    isolated[1][1, 2] = 3.0

    # Jointly altered readings describe another physically valid operating point.
    # Physics consistency alone cannot distinguish this from a real state change.
    coordinated = (
        {1: 10.0, 2: 5.0, 3: 2.0},
        {(1, 2): 2.5, (2, 3): 1.5, (1, 3): 2.0},
        {1: 4.5, 2: -1.0, 3: -3.5},
    )
    return {
        "valid": normal,
        "single_sensor_change": isolated,
        "coordinated_consistent_change": coordinated,
    }


def summarize(res):
    return {
        "max_ohm_V": max(abs(v) for k, v in res.items() if k.startswith("ohm_")),
        "max_kcl_A": max(abs(v) for k, v in res.items() if k.startswith("kcl_")),
        "abs_kvl_V": abs(res["kvl_loop_V"]),
        "abs_power_W": abs(res["power_balance_W"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/coupled_physics_demo.csv",
                        help="CSV output path")
    args = parser.parse_args()
    rows = []
    print("\nCOUPLED PHYSICS: THREE-BUS CONSISTENCY CHECK")
    print("DC resistive model; independent voltages, currents, injections")
    print("\n{:<32} {:>12} {:>12} {:>12} {:>13}".format(
        "Scenario", "Ohm max [V]", "KCL max [A]", "KVL [V]", "Power [W]"))
    print("-" * 88)
    for name, measurements in make_scenarios().items():
        residuals = physics_residuals(*measurements)
        values = summarize(residuals)
        rows.append({"scenario": name, **values, **residuals})
        print("{:<32} {:>12.4f} {:>12.4f} {:>12.4f} {:>13.4f}".format(
            name, *values.values()))

    assert all(abs(v) < 1e-9 for v in summarize(physics_residuals(
        *make_scenarios()["valid"])).values())
    assert all(abs(v) < 1e-9 for v in summarize(physics_residuals(
        *make_scenarios()["coordinated_consistent_change"])).values())
    detected = summarize(physics_residuals(*make_scenarios()["single_sensor_change"]))
    assert detected == {
        "max_ohm_V": 2.0, "max_kcl_A": 1.0,
        "abs_kvl_V": 2.0, "abs_power_W": 10.0,
    }, detected

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPASS: expected numerical checks matched. CSV saved to: {path}")
    print("NOTE: A zero residual means *internally consistent*, not *authentic*.")
    print("Real AC-grid KCL/KVL require topology, complex phasors, and uncertainty handling.")


if __name__ == "__main__":
    main()
