#!/usr/bin/env python3
"""CAPIN Coupled Physics: reproducible phase/sequence consistency experiment.

Run beside capinn.py and test_capin_physics_v2.py. Neither existing file is edited.

  python test_capin_coupled_physics.py --self-test
  python test_capin_coupled_physics.py --data_dir ./data --seed 2026 \
      --out_dir ./results/coupled_physics

What this DOES check on the actual CAPIN dataset:
  * consistency of independently listed phase and sequence magnitudes,
  * complex-power magnitude bounds from recorded sequence magnitudes,
  * phase/sequence energy identities,
  * combined, train-normal-calibrated residual patterns.

What it DOES NOT check without a verified grid topology:
  * nodal Kirchhoff current balance across branches,
  * Kirchhoff loop-voltage balance across electrical lines,
  * Ohm's law with branch impedances / paired endpoints,
  * whether consistent measurements are authentic or attack-free.

A synthetic three-bus case included in the self-test demonstrates that true
network residuals can identify a single-measurement error, but not a coordinated
change that remains physically self-consistent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from capinn import load_dataset, scenario_block_split
from test_capin_physics_v2 import (
    A,
    metrics,
    original_training_safe,
    prep_matrix,
    synthetic_phasor_row,
    v2_features,
)

MIN_DENOM = 1e-8


def _phasors(raw: pd.DataFrame, relay: int, kind: str, angle_unit: str):
    if kind == "v":
        mag_names = [f"R{relay}-PM{k}:V" for k in (1, 2, 3)]
        ang_names = [f"R{relay}-PA{k}:VH" for k in (1, 2, 3)]
        seq_names = [f"R{relay}-PM{k}:V" for k in (7, 8, 9)]
    else:
        mag_names = [f"R{relay}-PM{k}:I" for k in (4, 5, 6)]
        ang_names = [f"R{relay}-PA{k}:IH" for k in (4, 5, 6)]
        seq_names = [f"R{relay}-PM{k}:I" for k in (10, 11, 12)]
    needed = mag_names + ang_names + seq_names
    if not all(c in raw.columns for c in needed):
        return None
    mag = raw[mag_names].to_numpy(dtype=np.float64)
    angle = raw[ang_names].to_numpy(dtype=np.float64)
    if angle_unit == "degrees":
        angle = np.deg2rad(angle)
    ph = mag * np.exp(1j * angle)
    seq_mag = np.abs(raw[seq_names].to_numpy(dtype=np.float64))
    return ph, seq_mag


def sequence_components(ph: np.ndarray) -> np.ndarray:
    """Return sequence components ordered positive, negative, zero."""
    pos = (ph[:, 0] + A * ph[:, 1] + A**2 * ph[:, 2]) / 3
    neg = (ph[:, 0] + A**2 * ph[:, 1] + A * ph[:, 2]) / 3
    zero = ph.sum(axis=1) / 3
    return np.column_stack([pos, neg, zero])


def atomic_residuals(raw: pd.DataFrame, angle_unit: str = "degrees") -> pd.DataFrame:
    """Independent cross-representation tests: no power-system topology assumed.

    Energy identity (with X0/1/2 having the 1/3 transform normalization):
      sum |X_abc|^2 = 3 * sum |X_012|^2.

    Complex power magnitude bound for independently recorded *sequence magnitudes*:
      |sum V_phase * conj(I_phase)| <= 3 * sum |V_seq_k| |I_seq_k|.

    The power bound is a NECESSARY condition, not an equality or a power-flow law.
    Measurements must refer to matched 3-phase phasors and common scaling.
    """
    d: dict[str, np.ndarray] = {}
    for relay in range(1, 5):
        v = _phasors(raw, relay, "v", angle_unit)
        i = _phasors(raw, relay, "i", angle_unit)
        if v is None or i is None:
            continue
        vph, vseq = v
        iph, iseq = i
        vcalc = sequence_components(vph)
        icalc = sequence_components(iph)
        vbase = np.maximum(np.mean(np.abs(vph), axis=1), MIN_DENOM)
        ibase = np.maximum(np.mean(np.abs(iph), axis=1), MIN_DENOM)

        for component_id, label in enumerate(("positive", "negative", "zero")):
            d[f"R{relay}_v_{label}_resid"] = (
                np.abs(np.abs(vcalc[:, component_id]) - vseq[:, component_id]) / vbase
            )
            d[f"R{relay}_i_{label}_resid"] = (
                np.abs(np.abs(icalc[:, component_id]) - iseq[:, component_id]) / ibase
            )

        vph_energy = np.sum(np.abs(vph)**2, axis=1)
        iph_energy = np.sum(np.abs(iph)**2, axis=1)
        vsq_seq = 3 * np.sum(vseq**2, axis=1)
        isq_seq = 3 * np.sum(iseq**2, axis=1)
        d[f"R{relay}_voltage_energy_resid"] = (
            np.abs(vph_energy - vsq_seq) /
            np.maximum(np.maximum(vph_energy, vsq_seq), MIN_DENOM)
        )
        d[f"R{relay}_current_energy_resid"] = (
            np.abs(iph_energy - isq_seq) /
            np.maximum(np.maximum(iph_energy, isq_seq), MIN_DENOM)
        )

        phase_total_complex_power = np.sum(vph * np.conj(iph), axis=1)
        power_mag = np.abs(phase_total_complex_power)
        measured_seq_upper_bound = 3 * np.sum(vseq * iseq, axis=1)
        d[f"R{relay}_power_bound_violation"] = (
            np.maximum(power_mag - measured_seq_upper_bound, 0.0)
            / np.maximum(np.maximum(power_mag, measured_seq_upper_bound), MIN_DENOM)
        )
    if not d:
        raise ValueError("No complete voltage/current phasor+sequence fields found. Check CSV column names.")
    result = pd.DataFrame(d, index=raw.index)
    return result.replace([np.inf, -np.inf], np.nan)


def make_coupled_features(
    atomic: pd.DataFrame, train_normal_idx: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Calibrate all residual scales on TRAIN NORMAL rows, never validation/test.

    The new features are joint residual summaries and phase/sequence energy
    checks; the six existing per-relay sequence magnitude residuals are not
    re-appended to V2 to avoid needless duplicate features.
    """
    idx = np.asarray(train_normal_idx, dtype=int)
    if len(idx) < 10:
        raise ValueError("Need >=10 train-Natural rows to calibrate residuals")
    train_normal = atomic.iloc[idx]
    q95 = train_normal.quantile(0.95).fillna(0.0)
    # Use a nonzero floor for nearly exact identities. A low noise floor is
    # not a claim that 1e-6 is a physically certified tolerance.
    scales = q95.clip(lower=1e-6)
    norm = (atomic.fillna(0.0) / scales).clip(lower=0.0, upper=1e6)
    d: dict[str, np.ndarray] = {}
    per_relay_joint: list[np.ndarray] = []

    for relay in range(1, 5):
        key = f"R{relay}"
        vcols = [f"{key}_v_{c}_resid" for c in ("positive", "negative", "zero")]
        icols = [f"{key}_i_{c}_resid" for c in ("positive", "negative", "zero")]
        ev = f"{key}_voltage_energy_resid"
        ei = f"{key}_current_energy_resid"
        pb = f"{key}_power_bound_violation"
        if not all(c in atomic for c in vcols + icols + [ev, ei, pb]):
            continue
        # New physics constraints not present in V2.
        for c in (ev, ei, pb):
            d[c] = atomic[c].to_numpy(dtype=float)
        r = norm[vcols + icols + [ev, ei, pb]].to_numpy(dtype=float)
        v = norm[vcols + [ev]].to_numpy(dtype=float)
        i = norm[icols + [ei]].to_numpy(dtype=float)
        p = norm[pb].to_numpy(dtype=float)
        d[f"{key}_joint_rms"] = np.sqrt(np.mean(r*r, axis=1))
        d[f"{key}_joint_max"] = np.max(r, axis=1)
        d[f"{key}_joint_exceed_count"] = np.sum(r > 1.0, axis=1).astype(float)
        d[f"{key}_joint_vi_rms"] = np.sqrt(
            (np.mean(v*v, axis=1) + np.mean(i*i, axis=1)) / 2
        )
        # Cross-law interactions: co-occurring inconsistencies, not direct
        # independent physical equations.
        d[f"{key}_joint_power_sequence_coactivity"] = (
            np.minimum(d[f"{key}_joint_vi_rms"], p)
        )
        per_relay_joint.append(r)

    if not per_relay_joint:
        raise ValueError("No coupled relay groups generated")
    all_r = np.concatenate(per_relay_joint, axis=1)
    d["joint_global_rms"] = np.sqrt(np.mean(all_r * all_r, axis=1))
    d["joint_global_max"] = np.max(all_r, axis=1)
    d["joint_global_mean"] = np.mean(all_r, axis=1)
    d["joint_global_exceed_count"] = np.sum(all_r > 1.0, axis=1).astype(float)
    d["joint_relays_with_violation"] = sum(
        (d[f"R{r}_joint_exceed_count"] > 0).astype(float)
        for r in range(1, 5)
        if f"R{r}_joint_exceed_count" in d
    )
    d["joint_relay_rms_range"] = (
        np.max(np.column_stack([d[f"R{r}_joint_rms"] for r in range(1, 5)
                                if f"R{r}_joint_rms" in d]), axis=1)
        - np.min(np.column_stack([d[f"R{r}_joint_rms"] for r in range(1, 5)
                                 if f"R{r}_joint_rms" in d]), axis=1)
    )
    result = pd.DataFrame(d, index=atomic.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite combined feature values: check source data")
    return result, {str(k): float(v) for k, v in scales.items()}


def set_measured_sequence_from_phases(row: dict, relay=1, kind="v") -> dict:
    """Simulate a coordinated update keeping independently listed sequence magnitudes consistent."""
    out = row.copy()
    raw = pd.DataFrame([out])
    val = _phasors(raw, relay, kind, "degrees")
    if val is None:
        return out
    calc = np.abs(sequence_components(val[0])[0])
    if kind == "v":
        keys = [f"R{relay}-PM{k}:V" for k in (7, 8, 9)]
    else:
        keys = [f"R{relay}-PM{k}:I" for k in (10, 11, 12)]
    out.update(dict(zip(keys, map(float, calc))))
    return out


def dc_reference_three_bus() -> tuple[float, float, float, float]:
    """Ground-truth DC 3-bus branch/network errors on independent values."""
    v = np.array([10.0, 6.0, 2.0]); r = np.array([2.0, 2.0, 4.0])
    I = np.array([2.0, 2.0, 2.0]); injection = np.array([4.0, 0.0, -4.0])
    def check(c):
        # Branch directions: 1->2, 2->3, 1->3.
        ohm = np.array([v[0]-v[1], v[1]-v[2], v[0]-v[2]]) - c*r
        inferred_inj = np.array([c[0]+c[2], -c[0]+c[1], -c[2]-c[1]])
        kcl = injection - inferred_inj
        # Loop of IR-derived drops; not a direct KVL test of measured node voltages.
        current_loop = r[0]*c[0] + r[1]*c[1] - r[2]*c[2]
        power_diff = np.dot(v, injection) - np.sum(r * c*c)
        return max(np.abs(ohm)), max(np.abs(kcl)), abs(current_loop), abs(power_diff)
    zero = check(I)
    attack = check(np.array([3.0, 2.0, 2.0]))
    assert np.allclose(zero, 0.0), zero
    assert np.allclose(attack, [2.0, 1.0, 2.0, 10.0]), attack
    return attack


def self_test() -> None:
    balanced = synthetic_phasor_row()
    baseline = atomic_residuals(pd.DataFrame([balanced])).iloc[0]
    assert np.allclose(baseline.to_numpy(), 0, atol=1e-11), baseline

    tampered = balanced.copy()
    tampered["R1-PA2:VH"] += 15
    inconsistent = atomic_residuals(pd.DataFrame([tampered])).iloc[0]
    assert inconsistent["R1_v_negative_resid"] > 0.05
    assert inconsistent["R1_voltage_energy_resid"] < 1e-11  # phase magnitudes unchanged

    # Coordinated alteration updates the independently listed sequence
    # magnitudes so all measured cross-representation identities still hold.
    coherent = set_measured_sequence_from_phases(tampered)
    consistent_again = atomic_residuals(pd.DataFrame([coherent])).iloc[0]
    assert np.allclose(consistent_again.to_numpy(), 0, atol=1e-10), consistent_again

    wrong_i = balanced.copy()
    wrong_i["R1-PM10:I"] = 0.1
    low_bound = atomic_residuals(pd.DataFrame([wrong_i])).iloc[0]
    assert low_bound["R1_power_bound_violation"] > 0.9, low_bound

    # Exercise the training-only calibration and coupled score in addition to
    # the atomic formulas. Deliberately include 12 consistent training rows.
    bundle = [balanced.copy() for _ in range(12)] + [tampered, coherent, wrong_i]
    sample_atomic = atomic_residuals(pd.DataFrame(bundle))
    coupled, scales = make_coupled_features(sample_atomic, np.arange(12))
    assert coupled.iloc[12]["joint_global_rms"] > 1000
    assert np.isclose(coupled.iloc[13]["joint_global_rms"], 0, atol=1e-8)
    assert coupled.iloc[14]["joint_global_rms"] > 1000
    assert len(scales) == 9
    assert dc_reference_three_bus() == (2.0, 1.0, 2.0, 10.0)
    print("SELF-TEST PASSED:")
    print("  Mathematically consistent phase/sequence recordings -> zero residuals")
    print("  Single phase-angle corruption without sequence update -> detected")
    print("  Coordinated phase+sequence update -> still consistent (not authenticated)")
    print("  Measured sequence power bound corrupted -> detected")
    print("  Coupled train-only calibration responds to inconsistencies, not coherent updates")
    print("  Independent three-bus DC checks -> 2 V, 1 A, 2 V, 10 W discrepancy")


def diagnostics(atomic: pd.DataFrame, y: np.ndarray,
                train: np.ndarray, test: np.ndarray, scales: dict[str, float]):
    subsets = {
        "train_natural": train[y[train] == 0],
        "test_natural": test[y[test] == 0],
        "test_attack": test[y[test] == 1],
    }
    rows = []
    for name in atomic.columns:
        for subset, idx in subsets.items():
            values = atomic.iloc[idx][name].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            rows.append({
                "residual": name,
                "subset": subset,
                "n": len(values),
                "median": float(np.median(values)) if len(values) else np.nan,
                "p95": float(np.percentile(values, 95)) if len(values) else np.nan,
                "p99": float(np.percentile(values, 99)) if len(values) else np.nan,
                "fraction_above_train_natural_p95": float(np.mean(values > scales[name])) if len(values) else np.nan,
                "train_normal_p95_scale": scales[name],
            })
    return pd.DataFrame(rows)


def run(args) -> None:
    df = load_dataset(args.data_dir)
    y = (df["marker"] == "Attack").astype(int).to_numpy()
    train, val, test = scenario_block_split(y, df["scenario_block"].to_numpy(), args.seed)
    raw = df.drop(columns=["marker", "source_file", "scenario_block"])
    raw = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = raw.iloc[train].median(axis=0).fillna(0.0)
    raw = raw.fillna(medians).fillna(0.0)

    original = original_training_safe(raw, train)
    v2, v2groups = v2_features(raw, angle_unit=args.angle_unit)
    atom = atomic_residuals(raw, angle_unit=args.angle_unit)
    normal_train = train[y[train] == 0]
    coupled, scales = make_coupled_features(atom, normal_train)

    original = prep_matrix(original, train)
    v2 = prep_matrix(v2, train)
    coupled = prep_matrix(coupled, train)
    physically_new = [c for c in coupled if ("energy_resid" in c or "power_bound_violation" in c)]
    variants = {
        "Original physics only": original,
        "V2 all new physics": v2,
        "Coupled extension only": coupled,
        "Coupled new identities only": coupled[physically_new],
        "Original + coupled": pd.concat([original, coupled], axis=1),
        "V2 + coupled": pd.concat([v2, coupled], axis=1),
        "Original + V2": pd.concat([original, v2], axis=1),
        "Original + V2 + coupled": pd.concat([original, v2, coupled], axis=1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "split_seed": args.seed,
        "angle_unit_assumption": args.angle_unit,
        "sample_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "train_source_files": sorted(df["source_file"].iloc[train].unique().tolist()),
        "test_source_files": sorted(df["source_file"].iloc[test].unique().tolist()),
        "features": {"original": original.shape[1], "v2": v2.shape[1], "coupled_extension": coupled.shape[1]},
        "calibration": "95th percentile of each atomic residual on training Natural rows only, min scale 1e-6",
        "model": "ExtraTreesClassifier(n_estimators=80, min_samples_leaf=3, class_weight=balanced, n_jobs=-1)",
        "nonclaims": [
            "Coupled features are cross-representation consistency checks, not full network KCL/KVL.",
            "The phase/sequence power magnitude bound is a necessary inequality only.",
            "No verified line/bus topology, independent grid state, or spoofing ground truth is used.",
            "P/Q and sequence identities assume synchronized, compatible measurement channels and angle conventions.",
            "Normal-labeled data contain natural disturbances; false alarms cannot be inferred from physics alone.",
            "Single-split gains are exploratory; this held-out test set has already been inspected.",
        ],
    }
    (args.out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    diagnostics(atom, y, train, test, scales).to_csv(
        args.out_dir / "coupled_residual_diagnostics.csv", index=False)
    pd.DataFrame([{"feature": k, "group": "coupled_extension"} for k in coupled.columns]).to_csv(
        args.out_dir / "coupled_feature_inventory.csv", index=False)
    print(f"CAPIN Coupled Physics | rows={len(y):,} train={len(train):,} validation={len(val):,} test={len(test):,}", flush=True)
    print(f"Held-out blocks: {manifest['test_source_files']}", flush=True)
    print(f"Original={original.shape[1]}, V2={v2.shape[1]}, coupled={coupled.shape[1]} new features", flush=True)
    rows = []
    for label, frame in variants.items():
        x = frame.to_numpy(dtype=np.float64)
        model = ExtraTreesClassifier(
            n_estimators=80, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=args.seed,
        )
        model.fit(x[train], y[train])
        pval = model.predict_proba(x[val])[:, 1]
        ptest = model.predict_proba(x[test])[:, 1]
        row = metrics(label, y[val], pval, y[test], ptest)
        row["n_features"] = frame.shape[1]
        rows.append(row)
        print(f"{label:35s} Acc={row['test_accuracy']:.4f} "
              f"Balanced={row['test_balanced_accuracy']:.4f} "
              f"ROC={row['test_roc_auc']:.4f} FPR={row['test_fpr']:.4f}", flush=True)
    result = pd.DataFrame(rows)
    for baseline_name, suffix in (("Original physics only", "original"),
                                  ("Original + V2", "original_v2")):
        baseline = result.loc[result.configuration == baseline_name].iloc[0]
        for metric in ("test_accuracy", "test_balanced_accuracy", "test_roc_auc", "test_fpr"):
            result[f"delta_{metric}_vs_{suffix}"] = result[metric] - baseline[metric]
    result.to_csv(args.out_dir / "coupled_physics_comparison.csv", index=False)
    print("\nSaved:")
    for name in ("coupled_physics_comparison.csv", "coupled_residual_diagnostics.csv",
                 "coupled_feature_inventory.csv", "experiment_manifest.json"):
        print(" ", args.out_dir / name)
    print("\nInterpretation: these are phase/sequence consistency tests, NOT topology-aware KCL/KVL.")
    print("An internally consistent coordinated change can evade the physics residuals.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--data_dir", type=Path, default=Path("./data"))
    p.add_argument("--out_dir", type=Path, default=Path("./results/coupled_physics"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--angle-unit", choices=("degrees", "radians"), default="degrees")
    args = p.parse_args()
    self_test()
    if args.self_test:
        return
    run(args)


if __name__ == "__main__":
    main()
