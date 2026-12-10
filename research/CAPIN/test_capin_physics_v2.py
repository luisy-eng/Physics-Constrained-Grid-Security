#!/usr/bin/env python3
"""CAPIN Physics V2: original vs AC/sequence-derived features, same held-out blocks.

This is an experimental feature study, NOT a verified power-flow/KCL implementation.
Original capinn.py is imported but never edited.

Mac usage:
  python test_capin_physics_v2.py --self-test
  python test_capin_physics_v2.py --data_dir ./data --seed 2026 \
      --out_dir ./results/physics_v2

Assumptions to verify independently:
  * PA phase-angle channels are in degrees by default (or use --angle-unit radians).
  * PM phasor magnitudes share compatible bases; RMS phasors are required to
    label the V*conj(I) product as physical W/var rather than a power proxy.
  * PM7/8/9:V and PM10/11/12:I denote positive/negative/zero sequence.
  * No topology-aware KCL or line Ohm residual is computed in V2.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)

from capinn import build_physics_features, load_dataset, scenario_block_split

EPS = 1e-9
A = np.exp(2j * np.pi / 3)


def ratio_safe(numerator: np.ndarray, denominator: np.ndarray, eps: float=1e-6) -> np.ndarray:
    """Return NaN, not a huge invented ratio, when the physical denominator is ~0."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.where(np.abs(denominator) > eps, numerator / denominator, np.nan)


def v2_features(raw: pd.DataFrame, angle_unit: str="degrees") -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Compute phasor-based AC power, sequence ratios, and identities.

    For measured phase complex phasors Xa,Xb,Xc:
      X0=(Xa+Xb+Xc)/3
      X1=(Xa+a*Xb+a**2*Xc)/3
      X2=(Xa+a**2*Xb+a*Xc)/3, a=e^(j*120 deg).

    Compare reconstructed *magnitudes* with measured sequence magnitudes.
    The comparison is a measurement-consistency check, not anomaly ground truth.
    """
    if angle_unit not in ("degrees", "radians"):
        raise ValueError("angle_unit must be degrees or radians")
    out: dict[str, np.ndarray] = {}
    groups: dict[str, list[str]] = {"ac_power": [], "sequence_ratios": [], "sequence_consistency": []}
    all_cols = set(raw.columns)
    n = len(raw)

    def add(name: str, vals, group: str):
        x = np.asarray(vals, dtype=np.float64).reshape(n)
        x[~np.isfinite(x)] = np.nan
        out[name] = x
        groups[group].append(name)

    def complex_phases(relay: int, kind: str) -> np.ndarray | None:
        if kind == "v":
            mcols = [f"R{relay}-PM{k}:V" for k in (1, 2, 3)]
            acols = [f"R{relay}-PA{k}:VH" for k in (1, 2, 3)]
        else:
            mcols = [f"R{relay}-PM{k}:I" for k in (4, 5, 6)]
            acols = [f"R{relay}-PA{k}:IH" for k in (4, 5, 6)]
        if not all(c in all_cols for c in mcols + acols):
            return None
        mag = raw[mcols].to_numpy(dtype=float)
        ang = raw[acols].to_numpy(dtype=float)
        if angle_unit == "degrees":
            ang = np.deg2rad(ang)
        return mag * np.exp(1j * ang)

    for relay in range(1, 5):
        prefix = f"R{relay}"
        vph = complex_phases(relay, "v")
        iph = complex_phases(relay, "i")
        for kind, phasor in (("voltage", vph), ("current", iph)):
            if phasor is None:
                continue
            zer = (phasor[:, 0] + phasor[:, 1] + phasor[:, 2]) / 3
            pos = (phasor[:, 0] + A * phasor[:, 1] + A**2 * phasor[:, 2]) / 3
            neg = (phasor[:, 0] + A**2 * phasor[:, 1] + A * phasor[:, 2]) / 3
            calc = [np.abs(pos), np.abs(neg), np.abs(zer)]
            if kind == "voltage":
                cols = [f"{prefix}-PM{k}:V" for k in (7, 8, 9)]
            else:
                cols = [f"{prefix}-PM{k}:I" for k in (10, 11, 12)]
            if all(c in all_cols for c in cols):
                measured = [raw[c].to_numpy(dtype=float) for c in cols]
                base = np.maximum(np.mean(np.abs(phasor), axis=1), EPS)
                for label, expected, observed in zip(("positive", "negative", "zero"), calc, measured):
                    add(f"{prefix}_{kind}_seq_{label}_disagreement",
                        np.abs(expected - observed) / base, "sequence_consistency")
                add(f"{prefix}_{kind}_seq_mean_disagreement",
                    np.mean([np.abs(c - m) / base for c, m in zip(calc, measured)], axis=0),
                    "sequence_consistency")
                pos_mag = np.abs(measured[0]); neg_mag = np.abs(measured[1]); zero_mag = np.abs(measured[2])
                add(f"{prefix}_{kind}_negative_positive_ratio", ratio_safe(neg_mag, pos_mag), "sequence_ratios")
                add(f"{prefix}_{kind}_zero_positive_ratio", ratio_safe(zero_mag, pos_mag), "sequence_ratios")
                add(f"{prefix}_{kind}_positive_near_zero", (pos_mag <= 1e-6).astype(float), "sequence_ratios")

        if vph is not None and iph is not None:
            s = vph * np.conj(iph)  # per-phase complex power proxy
            for label, col in zip(("A", "B", "C"), range(3)):
                add(f"{prefix}_P_{label}_ac", np.real(s[:, col]), "ac_power")
                add(f"{prefix}_Q_{label}_ac", np.imag(s[:, col]), "ac_power")
                add(f"{prefix}_power_factor_{label}",
                    np.cos(np.angle(vph[:, col]) - np.angle(iph[:, col])), "ac_power")
            add(f"{prefix}_P_3phase_sum", np.real(s).sum(axis=1), "ac_power")
            add(f"{prefix}_Q_3phase_sum", np.imag(s).sum(axis=1), "ac_power")
            apparent_total = np.abs(s).sum(axis=1)
            add(f"{prefix}_phase_apparent_sum", apparent_total, "ac_power")
            add(f"{prefix}_overall_power_factor", ratio_safe(np.real(s).sum(axis=1), apparent_total), "ac_power")

    if not out:
        raise RuntimeError("No V2 features generated: check column names and phasor fields.")
    frame = pd.DataFrame(out, index=raw.index)
    return frame, groups


def original_training_safe(raw: pd.DataFrame, train: np.ndarray) -> pd.DataFrame:
    """CAPIN original features with global centering fixed to training-only reference."""
    physics, _ = build_physics_features(raw)
    log_cols = [c for c in raw.columns if "log" in c.lower() or c.endswith(":S")]
    if log_cols:
        sums = raw[log_cols].fillna(0).sum(axis=1)
        for suffix, label in ((":V", "voltage"), (":I", "current")):
            cols = [c for c in raw.columns if suffix in c]
            dst = f"log_{label}_correlation"
            if cols and dst in physics:
                train_reference = float(raw.iloc[train][cols].mean().mean())
                physics[dst] = sums * (raw[cols].mean(axis=1) - train_reference)
    return physics


def prep_matrix(frame: pd.DataFrame, train: np.ndarray) -> pd.DataFrame:
    """Fit all filling/clipping decisions on training data ONLY."""
    frame = frame.replace([np.inf, -np.inf], np.nan)
    medians = frame.iloc[train].median(axis=0).fillna(0)
    frame = frame.fillna(medians).fillna(0.0)
    # Values beyond training-derived percentiles may be very large. Clipping
    # is disabled to keep comparison fair to the previous Extra Trees baseline.
    return frame.astype(np.float64)


def threshold_from_validation(y: np.ndarray, prob: np.ndarray) -> float:
    fpr, tpr, cut = roc_curve(y, prob)
    idx = np.where(np.isfinite(cut))[0]
    j = max(idx, key=lambda k: (tpr[k] - fpr[k], -fpr[k]))
    return float(cut[j])


def metrics(name, y_val, p_val, y_test, p_test):
    cut = threshold_from_validation(y_val, p_val)
    labels = (p_test >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, labels, labels=[0, 1]).ravel()
    return {
        "configuration": name,
        "test_accuracy": accuracy_score(y_test, labels),
        "test_balanced_accuracy": balanced_accuracy_score(y_test, labels),
        "test_roc_auc": roc_auc_score(y_test, p_test),
        "test_f1": f1_score(y_test, labels, zero_division=0),
        "test_precision": precision_score(y_test, labels, zero_division=0),
        "test_recall": recall_score(y_test, labels, zero_division=0),
        "test_fpr": fp / (fp + tn) if fp + tn else 0,
        "test_fp": int(fp), "test_fn": int(fn),
        "validation_threshold": cut,
    }


def synthetic_phasor_row(b_angle_offset=0.0, seq_neg_override=None, angle_shift=0):
    """Balanced ABC phasors. Current lags voltage by 30 degrees."""
    d = {}
    vangles = [0, -120 + b_angle_offset, 120]
    iangles = [-30, -150 + b_angle_offset, 90]
    for i, (va, ia) in enumerate(zip(vangles, iangles)):
        d[f"R1-PM{i+1}:V"] = 120
        d[f"R1-PM{i+4}:I"] = 10
        d[f"R1-PA{i+1}:VH"] = va + angle_shift
        d[f"R1-PA{i+4}:IH"] = ia + angle_shift
    # Balanced nominal positive/negative/zero sequence readings.
    for c, val in zip(("R1-PM7:V", "R1-PM8:V", "R1-PM9:V"),
                      (120, 0 if seq_neg_override is None else seq_neg_override, 0)):
        d[c] = val
    for c, val in zip(("R1-PM10:I", "R1-PM11:I", "R1-PM12:I"), (10, 0, 0)):
        d[c] = val
    return d


def self_test():
    base = v2_features(pd.DataFrame([synthetic_phasor_row()]))[0].iloc[0]
    desired_p = 3 * 120 * 10 * math.cos(math.pi / 6)
    desired_q = 3 * 120 * 10 * math.sin(math.pi / 6)
    assert np.isclose(base["R1_P_3phase_sum"], desired_p, rtol=1e-11)
    assert np.isclose(base["R1_Q_3phase_sum"], desired_q, rtol=1e-11)
    assert np.isclose(base["R1_voltage_seq_mean_disagreement"], 0, atol=1e-12)
    assert np.isclose(base["R1_current_seq_mean_disagreement"], 0, atol=1e-12)
    assert np.isclose(base["R1_voltage_negative_positive_ratio"], 0, atol=1e-12)
    changed = v2_features(pd.DataFrame([synthetic_phasor_row(seq_neg_override=10)]))[0].iloc[0]
    assert changed["R1_voltage_seq_negative_disagreement"] > 0.08
    tampered = v2_features(pd.DataFrame([synthetic_phasor_row(b_angle_offset=10)]))[0].iloc[0]
    assert tampered["R1_voltage_seq_mean_disagreement"] > 0.001
    shifted = v2_features(pd.DataFrame([synthetic_phasor_row(angle_shift=27)]))[0].iloc[0]
    assert np.isclose(shifted["R1_P_3phase_sum"], desired_p, atol=1e-8)
    assert np.isclose(shifted["R1_voltage_seq_mean_disagreement"], 0, atol=1e-12)
    assert np.isnan(ratio_safe(np.array([5.]), np.array([0.]))[0])
    print("SELF TEST: PASS — AC P/Q, sequence identities, tampering sensitivity,")
    print("                 common-angle invariance and safe ratios.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic mathematical checks without the dataset")
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--out_dir", type=Path, default=Path("./results/physics_v2"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--angle-unit", choices=["degrees", "radians"], default="degrees",
                        help="Unit of PA phase-angle measurement fields; default degrees")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return

    if not Path("capinn.py").exists():
        raise SystemExit("Run from CAPIN directory containing capinn.py")
    df = load_dataset(args.data_dir)
    y = (df["marker"] == "Attack").astype(int).to_numpy()
    train, val, test = scenario_block_split(y, df["scenario_block"].to_numpy(), args.seed)
    raw = df.drop(columns=["marker", "source_file", "scenario_block"])
    raw = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = raw.iloc[train].median(axis=0).fillna(0)
    raw = raw.fillna(med).fillna(0)
    original = original_training_safe(raw, train)
    new, feature_groups = v2_features(raw, angle_unit=args.angle_unit)

    # Inspect whether the claimed sequence identity actually agrees with
    # Natural-labeled measurements before interpreting its residual physically.
    seq_cols = feature_groups["sequence_consistency"]
    diagnostic_rows = []
    for col in seq_cols:
        values = new[col].to_numpy(dtype=float)
        for subset, indices in (("train_natural", train[y[train] == 0]),
                                ("test_natural", test[y[test] == 0]),
                                ("test_attack", test[y[test] == 1])):
            z = values[indices]; z = z[np.isfinite(z)]
            diagnostic_rows.append({"feature": col, "subset": subset,
                                    "median": float(np.median(z)) if len(z) else np.nan,
                                    "p95": float(np.percentile(z, 95)) if len(z) else np.nan,
                                    "count": int(len(z))})

    problematic = [c for c in original if re.fullmatch(r"R[1-4]_ohm_error", c) or c == "power_balance_error"]
    reduced = original.drop(columns=problematic)
    variants: dict[str, pd.DataFrame] = {
        "Raw only": raw,
        "Original physics only": original,
        "Original minus unverified proxies": reduced,
        "V2 AC power only": new[feature_groups["ac_power"]],
        "V2 sequence ratios only": new[feature_groups["sequence_ratios"]],
        "V2 sequence identity only": new[feature_groups["sequence_consistency"]],
        "V2 all new physics": new,
        "Original + V2 new physics": pd.concat([original, new], axis=1),
        "Original reduced + V2": pd.concat([reduced, new], axis=1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "angle_unit": args.angle_unit,
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "train_blocks": sorted(set(df["source_file"].iloc[train])),
        "test_blocks": sorted(set(df["source_file"].iloc[test])),
        "new_features": feature_groups,
        "excluded_unverified_original_features": problematic,
        "caveats": [
            "The original CAPIN code is not modified.",
            "Raw imputation and engineered feature missing-fill use training statistics only.",
            "All models use identical ExtraTrees hyperparameters and scenario-block split.",
            "Thresholds optimized on validation data only.",
            "P and Q assume matched RMS phasor magnitudes and correct angle units.",
            "Measured sequence fields assumed to be positive, negative, zero order.",
            "Sequence identity residuals require unit/bases validation on real data.",
            "No topology-aware KCL, line Ohm residual or certified physical constraints claimed.",
            "Test performance cannot establish physical validity or causal feature benefit.",
        ],
    }
    (args.out_dir / "experiment_manifest.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame(diagnostic_rows).to_csv(args.out_dir / "sequence_identity_diagnostics.csv", index=False)
    pd.DataFrame([{"feature": c, "group": g} for g, cols in feature_groups.items() for c in cols]).to_csv(
        args.out_dir / "new_feature_inventory.csv", index=False)

    print(f"\nSamples={len(df):,}; train={len(train):,}, validation={len(val):,}, test={len(test):,}")
    print(f"Holdout source files: {info['test_blocks']}")
    print(f"Original physics={original.shape[1]}, V2 new physics={new.shape[1]}")
    print(f"Angle unit: {args.angle_unit} (verify against real measurement specification!)")
    results = []
    for label, frame in variants.items():
        frame = prep_matrix(frame, train)
        xx = frame.to_numpy(dtype=np.float64)
        model = ExtraTreesClassifier(
            n_estimators=80, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=args.seed,
        )
        model.fit(xx[train], y[train])
        p_val = model.predict_proba(xx[val])[:, 1]
        p_test = model.predict_proba(xx[test])[:, 1]
        row = metrics(label, y[val], p_val, y[test], p_test)
        row["n_features"] = xx.shape[1]
        results.append(row)
        print(f"  {label:36} Acc={row['test_accuracy']:.4f} Bal={row['test_balanced_accuracy']:.4f} AUC={row['test_roc_auc']:.4f} FPR={row['test_fpr']:.4f}")

    res = pd.DataFrame(results)
    baseline = res.loc[res.configuration == "Original physics only"].iloc[0]
    for column in ("test_accuracy", "test_balanced_accuracy", "test_roc_auc", "test_fpr"):
        res[f"delta_{column}_vs_original"] = res[column] - baseline[column]
    res.to_csv(args.out_dir / "physics_v2_comparison.csv", index=False)
    print("\nSaved:")
    for f in ("physics_v2_comparison.csv", "sequence_identity_diagnostics.csv", "new_feature_inventory.csv", "experiment_manifest.json"):
        print(" ", args.out_dir / f)
    print("\nIMPORTANT: If sequence identity residuals are large even on Natural rows,\nverify angle units and phasor reference/scaling before calling these physics constraints.")


if __name__ == "__main__":
    main()
