#!/usr/bin/env python3
"""Audit every CAPIN engineered physics feature and constraint on held-out acquisition blocks.

Run from the CAPIN repository directory:
    python test_capin_physics_features.py --data_dir ./data

Uses original CAPIN feature formulas, with training-only median imputation,
training-only centering of two cross-domain features, and training-only
constraint scaling. Does not modify capinn.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier

from capinn import (
    build_physics_features,
    load_dataset,
    normalize_frame,
    scenario_block_split,
)


def choose_threshold(y_val, p_val):
    """Choose a threshold by validation balanced accuracy (Youden's J)."""
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    valid = np.isfinite(thresholds)
    candidates = np.where(valid)[0]
    best = max(candidates, key=lambda j: (tpr[j] - fpr[j], -fpr[j]))
    return float(thresholds[best])


def report(name, group, y_val, p_val, y_test, p_test):
    threshold = choose_threshold(y_val, p_val)
    pred = (p_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "feature": name,
        "category": group,
        "test_accuracy": accuracy_score(y_test, pred),
        "test_balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, p_test),
        "test_f1": f1_score(y_test, pred, zero_division=0),
        "test_recall": tp / (tp + fn) if tp + fn else 0,
        "test_fpr": fp / (fp + tn) if fp + tn else 0,
        "threshold_from_validation": threshold,
        "test_fp": int(fp),
        "test_fn": int(fn),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--out_dir", type=Path, default=Path("./results/physics_tests"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data_dir)
    y = (df["marker"] == "Attack").astype(int).to_numpy()
    groups = df["scenario_block"].to_numpy()
    train, val, test = scenario_block_split(y, groups, args.seed)

    # The original prepare_data() fits its imputer on ALL rows.
    # Here the imputation median is learned from TRAIN only.
    x = df.drop(columns=["marker", "source_file", "scenario_block"])
    x = x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    train_medians = x.iloc[train].median(axis=0)
    x = x.fillna(train_medians).fillna(0.0)

    physics, constraints = build_physics_features(x)

    # Original build_physics_features() centers these two features using all rows.
    # Recalculate them using only training-set reference means.
    log_cols = [c for c in x.columns if "log" in c.lower() or c.endswith(":S")]
    if log_cols:
        log_sum = x[log_cols].fillna(0.0).sum(axis=1)
        vcols = [c for c in x.columns if ":V" in c]
        icols = [c for c in x.columns if ":I" in c]
        if vcols and "log_voltage_correlation" in physics:
            reference = x.iloc[train][vcols].mean().mean()
            physics["log_voltage_correlation"] = log_sum * (x[vcols].mean(axis=1) - reference)
        if icols and "log_current_correlation" in physics:
            reference = x.iloc[train][icols].mean().mean()
            physics["log_current_correlation"] = log_sum * (x[icols].mean(axis=1) - reference)

    constraints_scaled = normalize_frame(constraints, fit_index=train)
    print(f"Samples: {len(df):,}; train={len(train):,}; val={len(val):,}; test={len(test):,}")
    print(f"Features: raw={x.shape[1]}, engineered physics={physics.shape[1]}, constraints={constraints.shape[1]}")
    print("Each feature is tested ALONE using a shallow decision tree.")
    print("Thresholds are selected on validation data only; evaluation uses held-out blocks.\n")

    rows = []
    for category, frame in (("physics_feature", physics), ("constraint", constraints)):
        for feature in frame.columns:
            values = frame[[feature]].to_numpy(dtype=float)
            model = DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=100,
                class_weight="balanced", random_state=args.seed,
            )
            model.fit(values[train], y[train])
            p_val = model.predict_proba(values[val])[:, 1]
            p_test = model.predict_proba(values[test])[:, 1]
            rows.append(report(feature, category, y[val], p_val, y[test], p_test))

    feature_results = pd.DataFrame(rows).sort_values("test_balanced_accuracy", ascending=False)
    single_path = args.out_dir / "all_individual_physics_features.csv"
    feature_results.to_csv(single_path, index=False)
    print("TOP 15 INDIVIDUAL FEATURES (test set)")
    print(feature_results[["feature", "category", "test_accuracy", "test_balanced_accuracy", "test_roc_auc", "test_fpr"]].head(15).to_string(index=False, float_format=lambda n: f"{n:.4f}"))

    # Group-level comparison with one fixed classifier architecture.
    groups_to_test = {
        "Raw only": x,
        "Physics features only": physics,
        "Constraints only": constraints_scaled,
        "Raw + physics": pd.concat([x, physics], axis=1),
        "Raw + physics + constraints": pd.concat([x, physics, constraints_scaled.add_prefix("constraint_")], axis=1),
    }
    group_rows = []
    for name, frame in groups_to_test.items():
        matrix = frame.to_numpy(dtype=float)
        model = ExtraTreesClassifier(
            n_estimators=80, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=args.seed,
        )
        model.fit(matrix[train], y[train])
        p_val = model.predict_proba(matrix[val])[:, 1]
        p_test = model.predict_proba(matrix[test])[:, 1]
        group_rows.append(report(name, "feature_group", y[val], p_val, y[test], p_test))
        print(f"Completed group: {name}")

    group_results = pd.DataFrame(group_rows)
    group_path = args.out_dir / "physics_feature_group_comparison.csv"
    group_results.to_csv(group_path, index=False)
    print("\nFEATURE GROUP COMPARISON (held-out blocks)")
    print(group_results[["feature", "test_accuracy", "test_balanced_accuracy", "test_roc_auc", "test_fpr"]].to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print(f"\nSaved: {single_path}")
    print(f"Saved: {group_path}")


if __name__ == "__main__":
    main()
