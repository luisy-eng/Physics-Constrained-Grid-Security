#!/usr/bin/env python3
"""Exploratory topology-aware cross-relay checks on the real MSU/ORNL CAPIN dataset.

Requires existing capinn.py, test_capin_physics_v2.py, and
         test_capin_coupled_physics.py in the same directory.

Run:
  python test_capin_real_topology.py --self-test
  python -u test_capin_real_topology.py --data_dir ./data \
      --seed 2026 --out_dir ./results/real_topology

Physical limitations:
  * Manufacturer-provided line impedances, voltage bases, phase-reference
    conventions, breaker positions, loads, and bus injections are NOT verified.
  * Cross-end/current and voltage-drop models are empirically calibrated from
    training Natural rows, so they are *candidate consistency features*, NOT
    certified Kirchhoff/Ohm residuals. Natural contains faults and maintenance.
  * No trusted sensors, true nodal KCL, KVL loops, or AC state estimation.
  * The data6/data8/data9 held-out set has been examined in prior studies;
    improvements on it are exploratory, not new independent validation.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from capinn import load_dataset, scenario_block_split
from test_capin_physics_v2 import metrics, original_training_safe, prep_matrix, v2_features
from test_capin_coupled_physics import atomic_residuals, make_coupled_features

EPS = 1e-9
PAIRS = [(1, 2, "L1"), (3, 4, "L2")]


def get_phasors(raw: pd.DataFrame, relay: int, kind: str, unit: str = "degrees") -> np.ndarray:
    if kind == "voltage":
        mags = [f"R{relay}-PM{k}:V" for k in (1, 2, 3)]
        angles = [f"R{relay}-PA{k}:VH" for k in (1, 2, 3)]
    elif kind == "current":
        mags = [f"R{relay}-PM{k}:I" for k in (4, 5, 6)]
        angles = [f"R{relay}-PA{k}:IH" for k in (4, 5, 6)]
    else:
        raise ValueError(kind)
    required = mags + angles
    absent = [x for x in required if x not in raw.columns]
    if absent:
        raise ValueError(f"Missing {kind} phasor fields for R{relay}: {absent}")
    mag = raw[mags].to_numpy(dtype=np.float64)
    ang = raw[angles].to_numpy(dtype=np.float64)
    if unit == "degrees":
        ang = np.deg2rad(ang)
    return mag * np.exp(1j * ang)


def robust_complex_fit(x: np.ndarray, target: np.ndarray,
                       idx: np.ndarray, trim: float = 0.10) -> complex:
    """Fit target ≈ complex_coefficient*x on training Natural rows only.

    Remove zero/near-zero channels and trim largest *training* residuals.
    The returned value may be an empirical correction, not a physical parameter.
    """
    x = np.asarray(x)[idx]
    target = np.asarray(target)[idx]
    good = np.isfinite(x) & np.isfinite(target)
    xv, yv = x[good], target[good]
    if len(xv) < 10:
        raise ValueError("Too few finite train-Natural pairs")
    typical = float(np.percentile(np.abs(xv), 75))
    keep = np.abs(xv) > max(typical * 0.01, 1e-12)
    xv, yv = xv[keep], yv[keep]
    if len(xv) < 10:
        raise ValueError("Near-zero currents prevent reliable line model fitting")
    def fit(xx, yy):
        den = np.vdot(xx, xx).real
        return np.vdot(xx, yy) / den if den > EPS else 0j
    coef = fit(xv, yv)
    err = np.abs(yv - coef * xv)
    cutoff = float(np.quantile(err, 1 - trim))
    retained = err <= cutoff
    if retained.sum() >= 10:
        coef = fit(xv[retained], yv[retained])
    return complex(coef)


def fit_cross_line_models(raw: pd.DataFrame, train_normal: np.ndarray,
                          angle_unit: str) -> dict:
    """Fit current-end transfer and line-drop coefficients, not true law constants.

    I_from + k*I_to ≈ 0. For ideal same-side into-line current conventions,
    k≈1. Complex k can absorb unknown phase/scaling conventions.

    V_from - V_to ≈ Z_eff*I_from. Empirical Z_eff is not guaranteed to be the
    network's physical line impedance; shunts, breakers and faults confound it.
    """
    result = {}
    for r_from, r_to, label in PAIRS:
        v_from = get_phasors(raw, r_from, "voltage", angle_unit)
        v_to = get_phasors(raw, r_to, "voltage", angle_unit)
        i_from = get_phasors(raw, r_from, "current", angle_unit)
        i_to = get_phasors(raw, r_to, "current", angle_unit)
        model = {}
        for phase_i, phase in enumerate("ABC"):
            k = robust_complex_fit(i_to[:, phase_i], -i_from[:, phase_i], train_normal)
            z = robust_complex_fit(i_from[:, phase_i],
                                    v_from[:, phase_i] - v_to[:, phase_i], train_normal)
            model[phase] = {"k": k, "z_eff": z}
        result[label] = model
    return result


def topology_features(raw: pd.DataFrame, models: dict,
                      angle_unit: str = "degrees") -> pd.DataFrame:
    """Cross-relay consistency features from the documented two-line pairing.

    Raw and fitted residuals are normalized by the corresponding signal scales
    for basic comparability, not by certified sensor-error covariance.
    """
    out: dict[str, np.ndarray] = {}
    all_pair_current = []
    all_pair_drop = []
    for r_from, r_to, label in PAIRS:
        v1 = get_phasors(raw, r_from, "voltage", angle_unit)
        v2 = get_phasors(raw, r_to, "voltage", angle_unit)
        i1 = get_phasors(raw, r_from, "current", angle_unit)
        i2 = get_phasors(raw, r_to, "current", angle_unit)
        current_scores = []
        drop_scores = []
        for j, phase in enumerate("ABC"):
            k = models[label][phase]["k"]
            z = models[label][phase]["z_eff"]
            i_scale = np.maximum((np.abs(i1[:, j]) + np.abs(k * i2[:, j])) / 2, 1e-3)
            v_scale = np.maximum((np.abs(v1[:, j]) + np.abs(v2[:, j])) / 2, 1e-3)
            r_current = np.abs(i1[:, j] + k * i2[:, j]) / i_scale
            r_drop = np.abs(v1[:, j] - v2[:, j] - z * i1[:, j]) / v_scale
            out[f"{label}_phase_{phase}_current_end_disagreement"] = r_current
            out[f"{label}_phase_{phase}_line_drop_disagreement"] = r_drop
            current_scores.append(r_current)
            drop_scores.append(r_drop)
        current_scores = np.stack(current_scores, axis=1)
        drop_scores = np.stack(drop_scores, axis=1)
        out[f"{label}_current_mean"] = current_scores.mean(axis=1)
        out[f"{label}_current_max"] = current_scores.max(axis=1)
        out[f"{label}_drop_mean"] = drop_scores.mean(axis=1)
        out[f"{label}_drop_max"] = drop_scores.max(axis=1)
        out[f"{label}_joint_magnitude"] = np.sqrt(
            np.mean(np.column_stack([current_scores, drop_scores])**2, axis=1)
        )
        all_pair_current.append(current_scores)
        all_pair_drop.append(drop_scores)
    # R2 and R3 are adjacent to the middle bus in the documented schematic.
    # A difference is an empirical check; breaker status matters.
    v2 = get_phasors(raw, 2, "voltage", angle_unit)
    v3 = get_phasors(raw, 3, "voltage", angle_unit)
    ctr = []
    for j, phase in enumerate("ABC"):
        scale = np.maximum((np.abs(v2[:, j]) + np.abs(v3[:, j])) / 2, 1e-3)
        x = np.abs(v2[:, j] - v3[:, j]) / scale
        out[f"center_phase_{phase}_voltage_disagreement"] = x
        ctr.append(x)
    out["center_voltage_mean"] = np.mean(ctr, axis=0)
    out["center_voltage_max"] = np.max(ctr, axis=0)
    cstack = np.concatenate(all_pair_current, axis=1)
    dstack = np.concatenate(all_pair_drop, axis=1)
    out["all_line_current_mean"] = cstack.mean(axis=1)
    out["all_line_drop_mean"] = dstack.mean(axis=1)
    out["all_line_combined_max"] = np.maximum(cstack.max(axis=1), dstack.max(axis=1))
    features = pd.DataFrame(out, index=raw.index)
    return features.replace([np.inf, -np.inf], np.nan)


def calibrated_score(features: pd.DataFrame, train_normal: np.ndarray):
    """Unsupervised score; threshold *only* from train Natural rows."""
    normal = features.iloc[train_normal].replace([np.inf, -np.inf], np.nan)
    floors = normal.quantile(0.95).fillna(0).clip(lower=1e-4)
    score = (features.fillna(normal.median()).fillna(0) / floors).clip(0, 1e4)
    # Include only one score from each approximate constraint family to reduce
    # redundant double-counting of phase and aggregate features.
    keycols = ["L1_current_mean", "L2_current_mean", "L1_drop_mean",
               "L2_drop_mean", "center_voltage_mean"]
    score = np.sqrt((score[keycols]**2).mean(axis=1))
    cut = float(np.quantile(score.iloc[train_normal], 0.95))
    return score, cut, floors


def _case_metrics(y_test: np.ndarray, probability: np.ndarray, cut: float,
                  name: str) -> dict:
    from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix
    positive = probability >= cut
    tn, fp, fn, tp = confusion_matrix(y_test, positive, labels=[0, 1]).ravel()
    return {"configuration": name, "test_accuracy": accuracy_score(y_test, positive),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, positive),
            "test_roc_auc": roc_auc_score(y_test, probability),
            "test_fpr": fp/(fp+tn), "test_recall": tp/(tp+fn),
            "test_fp": int(fp), "test_fn": int(fn), "validation_threshold": cut}


def get_examples_for_self_test(n: int = 48) -> pd.DataFrame:
    """Physically self-consistent 2-line/3-bus DC resistive network using AC phasors.

    Each phase is a rotation of the same per-phase resistive circuit. All four
    relays measure the connected line ends, with into-line current conventions.
    """
    result = []
    for j in range(n):
        amp = 1.0 + 0.01*j
        buses = [10*amp, 6*amp, 2*amp]
        I12 = (buses[0]-buses[1])/2
        I23 = (buses[1]-buses[2])/2
        for_invalid = {}
        for phase, a in enumerate([0, -120, 120]):
            theta = np.exp(1j*np.deg2rad(a))
            arr = [(1, buses[0], I12), (2, buses[1], -I12),
                   (3, buses[1], I23), (4, buses[2], -I23)]
            for relay, v, i in arr:
                vv, ii = theta*v, theta*i
                for_invalid[f"R{relay}-PM{phase+1}:V"] = abs(vv)
                for_invalid[f"R{relay}-PA{phase+1}:VH"] = np.rad2deg(np.angle(vv))
                for_invalid[f"R{relay}-PM{phase+4}:I"] = abs(ii)
                for_invalid[f"R{relay}-PA{phase+4}:IH"] = np.rad2deg(np.angle(ii))
        result.append(for_invalid)
    return pd.DataFrame(result)


def self_test() -> None:
    raw = get_examples_for_self_test()
    idx = np.arange(40)
    model = fit_cross_line_models(raw, idx, "degrees")
    features = topology_features(raw, model)
    assert np.max(np.abs(features.to_numpy())) < 1e-7, features.max()
    assert abs(model["L1"]["A"]["k"] - 1) < 1e-8
    assert abs(model["L1"]["A"]["z_eff"] - 2) < 1e-8
    assert abs(model["L2"]["A"]["z_eff"] - 2) < 1e-8

    corrupted = raw.iloc[[41]].copy()
    corrupted.loc[corrupted.index[0], "R1-PM4:I"] *= 1.5
    anomaly = topology_features(corrupted, model).iloc[0]
    assert anomaly["L1_phase_A_current_end_disagreement"] > 0.2
    assert anomaly["L1_phase_A_line_drop_disagreement"] > 0.1
    assert anomaly["L2_current_mean"] < 1e-7

    # Coordinated physical change: shift middle-bus voltage and recompute the
    # corresponding currents. No verified external ground truth to flag it.
    updated = raw.iloc[[41]].copy()
    for phase, a in enumerate([0, -120, 120]):
        theta = np.exp(1j*np.deg2rad(a))
        scale = 1+0.01*41
        v1, v2, v3 = 10*scale, 5*scale, 2*scale
        i12 = (v1-v2)/2
        i23 = (v2-v3)/2
        for relay, voltage, current in ((1,v1,i12),(2,v2,-i12),
                                        (3,v2,i23),(4,v3,-i23)):
            updated.loc[updated.index[0], f"R{relay}-PM{phase+1}:V"] = voltage
            updated.loc[updated.index[0], f"R{relay}-PA{phase+1}:VH"] = a
            updated.loc[updated.index[0], f"R{relay}-PM{phase+4}:I"] = abs(current)
            updated.loc[updated.index[0], f"R{relay}-PA{phase+4}:IH"] = np.rad2deg(
                np.angle(theta*current))
    coherent = topology_features(updated, model)
    assert coherent.max().max() < 1e-7, coherent.max()
    print("SELF-TEST PASSED: known two-line electrical states; isolated current change detected; coordinated consistent change remains consistent")


def run(args):
    print("Loading MSU/ORNL CAPIN data...", flush=True)
    df = load_dataset(args.data_dir)
    labels = (df["marker"] == "Attack").astype(int).to_numpy()
    train, val, test = scenario_block_split(labels, df["scenario_block"].to_numpy(), args.seed)
    normal_train = train[labels[train] == 0]
    raw = df.drop(columns=["marker", "source_file", "scenario_block"])
    raw = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw = raw.fillna(raw.iloc[train].median()).fillna(0)
    print(f"Rows={len(df):,} train={len(train):,} val={len(val):,} test={len(test):,}", flush=True)
    print("Fitting empirical cross-line coefficients on TRAIN NATURAL rows only...", flush=True)
    coeffs = fit_cross_line_models(raw, normal_train, args.angle_unit)
    top = topology_features(raw, coeffs, args.angle_unit)
    atomic = atomic_residuals(raw, args.angle_unit)
    coupled, scales = make_coupled_features(atomic, normal_train)
    original = original_training_safe(raw, train)
    v2, _ = v2_features(raw, args.angle_unit)
    original, v2, coupled, top = [prep_matrix(x, train) for x in (original, v2, coupled, top)]

    score, cut, floors = calibrated_score(top, normal_train)
    variants = {
        "Original physics": original,
        "Original + V2": pd.concat([original, v2], axis=1),
        "Original + V2 + coupled": pd.concat([original, v2, coupled], axis=1),
        "Paired-line features only": top,
        "Original + V2 + paired-line": pd.concat([original, v2, top], axis=1),
        "Original + V2 + coupled + paired-line": pd.concat([original, v2, coupled, top], axis=1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "MSU/ORNL binary CSV, labels Attack vs Natural",
        "seed": args.seed,
        "train": len(train), "validation": len(val), "test": len(test),
        "train_blocks": sorted(df["source_file"].iloc[train].unique().tolist()),
        "test_blocks": sorted(df["source_file"].iloc[test].unique().tolist()),
        "line_to_relay_pairs": {"Line1": [1,2], "Line2": [3,4]},
        "phase_angle_assumption": args.angle_unit,
        "calibration_class": "training Natural only (contains legitimate faults and maintenance)",
        "limitations": [
            "Cross-end coefficients estimated from data, not certified line parameters",
            "No trusted independent sensor or attack provenance",
            "No measured nodal injection; no true KCL/KVL/AC power-flow verification",
            "Not a direct evaluation of the synthetic STRATOS detector on real data",
            "Held-out blocks have been inspected previously; exploratory results only",
            "If the two-end phasors are not appropriately time-aligned, residuals may not be meaningful",
        ]
    }
    (args.out_dir/"experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    print("\nTESTED CONFIGURATIONS (same Extra Trees classifier, same split):", flush=True)
    for name, frame in variants.items():
        xx = frame.to_numpy(dtype=np.float64)
        model = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=3,
                     class_weight="balanced", n_jobs=-1, random_state=args.seed)
        model.fit(xx[train], labels[train])
        p_val = model.predict_proba(xx[val])[:, 1]
        p_test = model.predict_proba(xx[test])[:, 1]
        result = metrics(name, labels[val], p_val, labels[test], p_test)
        result["n_features"] = frame.shape[1]
        rows.append(result)
        print(f" {name:40s} Acc={result['test_accuracy']:.4f} Balanced={result['test_balanced_accuracy']:.4f} ROC-AUC={result['test_roc_auc']:.4f} FPR={result['test_fpr']:.4f}", flush=True)
    naive = _case_metrics(labels[test], score.iloc[test].to_numpy(), cut,
                          "Paired-line consistency score (unsupervised)")
    naive["n_features"] = 5
    rows.append(naive)
    print(f" {naive['configuration']:40s} Acc={naive['test_accuracy']:.4f} Balanced={naive['test_balanced_accuracy']:.4f} ROC-AUC={naive['test_roc_auc']:.4f} FPR={naive['test_fpr']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(args.out_dir/"real_topology_comparison.csv", index=False)

    scales_df = pd.DataFrame([{"line": line, "phase": phase,
        "current_coefficient_real": float(coef["k"].real),
        "current_coefficient_imag": float(coef["k"].imag),
        "effective_Z_real": float(coef["z_eff"].real),
        "effective_Z_imag": float(coef["z_eff"].imag)}
        for line, phases in coeffs.items() for phase, coef in phases.items()])
    scales_df.to_csv(args.out_dir/"fitted_line_parameters.csv", index=False)
    checkcols = ["L1_current_mean", "L2_current_mean", "L1_drop_mean", "L2_drop_mean", "center_voltage_mean"]
    diagnostic_rows=[]
    for col in checkcols:
        thresh = float(top.iloc[normal_train][col].quantile(.95))
        for group, idc in {"train_natural": normal_train,
                           "test_natural": test[labels[test]==0],
                           "test_attack": test[labels[test]==1]}.items():
            v = top.iloc[idc][col].to_numpy()
            diagnostic_rows.append({"feature": col, "subset": group,
                "n": len(v), "median": float(np.median(v)),
                "p95": float(np.percentile(v,95)),
                "fraction_above_train_normal_95": float(np.mean(v > thresh)),
                "threshold_train_normal_95": thresh})
    pd.DataFrame(diagnostic_rows).to_csv(args.out_dir/"line_residual_diagnostics.csv", index=False)
    print("\nWrote real_topology_comparison.csv, fitted_line_parameters.csv, line_residual_diagnostics.csv, experiment_manifest.json", flush=True)
    print("IMPORTANT: These are training-calibrated cross-relay/line consistency proxies, not verified network-law residuals.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, default=Path("./data"))
    p.add_argument("--out_dir", type=Path, default=Path("./results/real_topology"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--angle-unit", choices=["degrees", "radians"], default="degrees")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    self_test()
    if not args.self_test:
        run(args)


if __name__ == "__main__":
    main()
