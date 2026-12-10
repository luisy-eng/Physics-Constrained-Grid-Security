#!/usr/bin/env python3
"""Run the *unchanged* original CAPIN core on IEEE14 and organize the outputs.

This is an orchestration/reporting utility. It does not import, patch, or
modify the original CAPIN training architecture. It calls the already existing
`train_ieee14_original_capin.py` adapter as a child process.

Usage (from ~/Research/CAPIN):
  python -u run_ieee14_capin_organized.py --data ./data_external/IEEE14/IEEE14.csv
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict

BEHAVIORS = ("step", "ramp", "pulse", "random", "replay")
FAMILIES = ("additive", "deductive", "combined")


def class_info(class_id: int):
    if class_id == 0:
        return "normal", "normal", "normal", "normal"
    if not 1 <= class_id <= 30:
        return f"unknown_{class_id}", "unknown", "unknown", "unknown"
    i = class_id - 1
    family = FAMILIES[i // 10]
    target = "random_node" if i % 10 < 5 else "vulnerable_node"
    behavior = BEHAVIORS[i % 5]
    return f"{family} | {target} | {behavior}", family, target, behavior


def safe_rate(value):
    try:
        return 100.0 * float(value)
    except (ValueError, TypeError):
        return float("nan")


def pct(v):
    return f"{safe_rate(v):.3f}%"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, headers):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_class_rates(rows, field):
    groups = defaultdict(lambda: {"samples": 0, "weighted_alarms": 0.0,
                                  "categories": 0, "seen": 0})
    for r in rows:
        if r["class_id"] == 0:
            continue
        key = r[field]
        g = groups[key]
        g["samples"] += r["samples"]
        g["weighted_alarms"] += r["samples"] * r["alarm_rate"]
        g["categories"] += 1
        g["seen"] += int(r["seen_in_training"])
    result = []
    for k, g in sorted(groups.items()):
        n = g["samples"]
        result.append({"group": k, "samples": n,
                       "estimated_detected": round(g["weighted_alarms"]),
                       "detection_rate": g["weighted_alarms"] / n if n else float("nan"),
                       "categories": g["categories"],
                       "categories_seen_in_training": g["seen"]})
    return result


def markdown_table(headers, rows):
    h = "| " + " | ".join(headers) + " |"
    s = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |"
            for row in rows]
    return "\n".join([h, s, *body])


def graph_behavior_chart(out: Path, by_behavior):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    ordered = {r["group"]: r for r in by_behavior}
    labels = list(BEHAVIORS)
    values = [100 * ordered[k]["detection_rate"] if k in ordered else 0 for k in labels]
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    bars = ax.bar(labels, values)
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("CAPIN on IEEE14 — Detection by attack behavior")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    for rect, val in zip(bars, values):
        ax.text(rect.get_x() + rect.get_width() / 2, min(102, val + 2),
                f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = out / "charts" / "attack_detection_by_behavior.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def render_results(out: Path, cli_args, wall_time: float):
    metrics_path = out / "model_comparison.csv"
    classes_path = out / "per_attack_class_rates.csv"
    manifest_path = out / "experiment_manifest.json"
    missing = [str(p) for p in [metrics_path, classes_path, manifest_path] if not p.is_file()]
    if missing:
        raise RuntimeError("Training finished but expected output files are missing: " + ", ".join(missing))

    metrics = read_csv(metrics_path)
    raw_classes = read_csv(classes_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = []
    for r in raw_classes:
        cid = int(r["class_id"])
        label, family, target, behavior = class_info(cid)
        classes.append({"class_id": cid, "description": label, "family": family,
                        "target": target, "behavior": behavior,
                        "samples": int(r["samples"]),
                        "alarm_rate": float(r["alarm_rate"]),
                        "seen_in_training": str(r["seen_in_training"]).lower() == "true"})
    by_behavior = aggregate_class_rates(classes, "behavior")
    by_family = aggregate_class_rates(classes, "family")
    write_csv(out / "attack_behavior_summary.csv", by_behavior,
              ["group", "samples", "estimated_detected", "detection_rate",
               "categories", "categories_seen_in_training"])
    write_csv(out / "attack_family_summary.csv", by_family,
              ["group", "samples", "estimated_detected", "detection_rate",
               "categories", "categories_seen_in_training"])
    write_csv(out / "attack_class_labeled.csv", classes,
              ["class_id", "description", "family", "target", "behavior",
               "samples", "alarm_rate", "seen_in_training"])

    chart = graph_behavior_chart(out, by_behavior)
    primary = next((r for r in metrics if r["evaluation"] == "all_test"), metrics[0])

    md = ["# IEEE14 — CAPIN Experimental Results", "",
          f"**Run folder:** `{out.name}`  ",
          f"**Configuration:** `{primary['configuration']}`  ",
          f"**Dataset:** `{cli_args.data}`  ",
          f"**Original CAPIN:** `{cli_args.capin_module}` (source SHA-256 saved in manifest)  ",
          f"**Wall time:** {wall_time/60:.1f} minutes  ",
          f"**Train / validation / test:** {manifest['train_rows']:,} / {manifest['val_rows']:,} / {manifest['test_rows']:,} rows  ",
          f"**Measured columns:** {manifest['raw_features']} raw, {manifest['physics_features']} adapted physics, {manifest['constraint_features']} candidate constraints  ",
          f"**Learners:** {', '.join(manifest['learner_types'])}  ",
          f"**Ensemble weights:** {', '.join(f'{float(w):.4f}' for w in manifest['weights'])}  ",
          f"**Decision threshold:** {float(manifest['threshold']):.4f}",
          "", "## 1. Summary metrics", "",
          markdown_table(["Evaluation", "Samples", "Accuracy", "Balanced acc.",
                          "ROC-AUC", "PR-AUC", "Recall", "FPR", "FN", "FP"],
                         [[r["evaluation"], r["samples"], pct(r["accuracy"]),
                           pct(r["balanced_accuracy"]), pct(r["roc_auc"]), pct(r["pr_auc"]),
                           pct(r["recall"]), pct(r["fpr"]), r["fn"], r["fp"]] for r in metrics]),
          "", "## 2. Detection by attack behavior", "",
          markdown_table(["Behavior", "Test attacks", "Approx. detected", "Detection rate"],
                         [[r["group"], r["samples"], r["estimated_detected"],
                           pct(r["detection_rate"])] for r in by_behavior]),
          "", "## 3. Detection by attack family", "",
          markdown_table(["Family", "Test attacks", "Approx. detected", "Detection rate"],
                         [[r["group"], r["samples"], r["estimated_detected"],
                           pct(r["detection_rate"])] for r in by_family]),
          "", "## 4. Per-class attack detection", "",
          markdown_table(["ID", "Type / target / behavior", "Samples", "Alarm rate", "Seen in training"],
                         [[r["class_id"], r["description"], r["samples"], pct(r["alarm_rate"]),
                           "yes" if r["seen_in_training"] else "no"] for r in classes]),
          "", "## 5. Interpretation and limitations", "",
          "- This is the **original CAPIN training/ensemble architecture** imported from `capinn.py`,",
          "  but IEEE14 requires adapted physics features because it has flows and injections rather than relay phasors.",
          "- The `ieee14` feature mode uses **candidate** signed bus-power-balance relationships.",
          "  These are not certified AC power-flow equations until measurement units, directions and line losses are validated.",
          "- `as-written` normalization reproduces the CAPIN implementation's use of the full dataset",
          "  to normalize constraint features, which is an unlabeled test-data leakage risk.",
          "- A chronological split tests later observations, not unseen attack mechanisms unless `--holdout-labels` is specified.",
          "- Per-behavior *estimated detected* counts are rounded sums of per-class alarm-rate × sample-count.",
          "- Results cannot be compared directly with earlier Extra Trees-only runs as identical CAPIN implementations.",
          "", "## 6. Saved outputs", "",
          "- `terminal_log.txt`: original run log", "- `model_comparison.csv`: complete metrics",
          "- `per_attack_class_rates.csv`: original class-level alarm rates",
          "- `attack_class_labeled.csv`: human-readable label legend with results",
          "- `attack_behavior_summary.csv`: step/ramp/pulse/random/replay summaries",
          "- `attack_family_summary.csv`: additive/deductive/combined summaries",
          "- `experiment_manifest.json`: model weights, splits, code fingerprint, limitations",
          "- `run_metadata.json`: exact command and runtime",
          "- `charts/attack_detection_by_behavior.png`: visualization (if matplotlib is installed)",
          "- `capin_ieee14_trained_models.joblib`: trained models (if --save-model enabled)",
          ""]
    (out / "RESULTS_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "=" * 74)
    print("  SECTION A — OVERALL CAPIN RESULTS")
    print("=" * 74)
    for r in metrics:
        print(f"  {r['evaluation']:<22} ROC-AUC={pct(r['roc_auc']):>10}  "
              f"Accuracy={pct(r['accuracy']):>10}  "
              f"Recall={pct(r['recall']):>10}  "
              f"FPR={pct(r['fpr']):>10}  "
              f"FP={int(r['fp']):>5}  FN={int(r['fn']):>6}")
    print("\n" + "=" * 74)
    print("  SECTION B — ATTACK DETECTION BY BEHAVIOR")
    print("=" * 74)
    for name in BEHAVIORS:
        r = next((r for r in by_behavior if r["group"] == name), None)
        if r:
            print(f"  {name:<9} {r['samples']:>7} samples    detection={pct(r['detection_rate']):>10}")
    print("\n" + "=" * 74)
    print("  SECTION C — ATTACK DETECTION BY FAMILY")
    print("=" * 74)
    for name in FAMILIES:
        r = next((r for r in by_family if r["group"] == name), None)
        if r:
            print(f"  {name:<10} {r['samples']:>7} samples    detection={pct(r['detection_rate']):>10}")
    print("\n" + "=" * 74)
    print("  SECTION D — MODEL DETAILS")
    print("=" * 74)
    print("  Learners: " + ", ".join(manifest["learner_types"]))
    print("  Weights:  " + ", ".join(f"{float(w):.4f}" for w in manifest["weights"]))
    print(f"  Threshold: {manifest['threshold']:.4f}")
    print(f"  Train/Val/Test: {manifest['train_rows']:,} / {manifest['val_rows']:,} / {manifest['test_rows']:,}")
    print("\n" + "=" * 74)
    print("  SECTION E — FILES SAVED")
    print("=" * 74)
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(out)}")
    print(f"\n  RESULTS DIRECTORY: {out}\n")
    return chart


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="./data_external/IEEE14/IEEE14.csv")
    p.add_argument("--capin-module", default="./capinn.py")
    p.add_argument("--trainer", default="./train_ieee14_original_capin.py")
    p.add_argument("--out-root", default="./results/ieee14_capin_organized")
    p.add_argument("--run-name", default="", help="Optional unique folder name; otherwise timestamped")
    p.add_argument("--normal-label", type=int, default=0)
    p.add_argument("--split", choices=["chronological", "random"], default="chronological")
    p.add_argument("--physics-mode", choices=["ieee14", "none", "original-relay"], default="ieee14")
    p.add_argument("--normalization", choices=["as-written", "train-only"], default="as-written")
    p.add_argument("--holdout-labels", default="")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--purge", type=int, default=3)
    p.add_argument("--max-rows", type=int, default=0, help="0=full dataset; a positive number is a smoke test only")
    p.add_argument("--no-save-model", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Check source/data and run built-in physics self-test")
    args = p.parse_args()

    trainer, capin, data = (Path(args.trainer).expanduser().resolve(),
                            Path(args.capin_module).expanduser().resolve(),
                            Path(args.data).expanduser().resolve())
    for label, path in [("training adapter", trainer), ("original CAPIN source", capin), ("IEEE14 CSV", data)]:
        if not path.is_file():
            p.error(f"Missing {label}: {path}")
    if args.normal_label != 0:
        p.error("The legend verifies normal class ID 0; use --normal-label 0")
    print("\n" + "=" * 74, flush=True)
    print("  IEEE14 — ORGANIZED ORIGINAL CAPIN EXPERIMENT", flush=True)
    print("=" * 74, flush=True)
    print(f"  Original CAPIN: {capin}", flush=True)
    print(f"  IEEE14 data:    {data}", flush=True)
    print(f"  Physics mode:   {args.physics_mode}", flush=True)
    print(f"  Normalization:  {args.normalization}", flush=True)
    print(f"  Holdout:        {args.holdout_labels or 'none (all known behaviors)'}", flush=True)
    print(f"  Samples:        {'ALL available' if args.max_rows == 0 else f'{args.max_rows} smoke samples'}", flush=True)
    if args.check_only:
        print("\n  Running built-in adapter validation...", flush=True)
        result = subprocess.run([sys.executable, str(trainer), "--self-test", "--capin-module", str(capin)],
                                check=False)
        raise SystemExit(result.returncode)

    if args.run_name:
        if args.run_name in (".", "..") or "/" in args.run_name or "\\" in args.run_name:
            p.error("--run-name must be one folder name without slash")
        run_name = args.run_name
    else:
        run_name = datetime.now().strftime("capin_ieee14_%Y%m%d_%H%M%S")
    out = Path(args.out_root).expanduser().resolve() / run_name
    if out.exists():
        p.error(f"Run directory already exists (never overwrite past results): {out}")
    (out / "charts").mkdir(parents=True)

    cmd = [sys.executable, "-u", str(trainer),
           "--data", str(data), "--capin-module", str(capin),
           "--normal-label", str(args.normal_label),
           "--split", args.split, "--physics-mode", args.physics_mode,
           "--normalization", args.normalization,
           "--seed", str(args.seed), "--purge", str(args.purge),
           "--out_dir", str(out)]
    if args.holdout_labels:
        cmd += ["--holdout-labels", args.holdout_labels]
    if args.max_rows:
        cmd += ["--max-rows", str(args.max_rows)]
    if not args.no_save_model:
        cmd += ["--save-model"]

    source_before = hashlib.sha256(capin.read_bytes()).hexdigest()
    started = datetime.now().astimezone()
    t0 = time.monotonic()
    meta = {"start_time_local": started.isoformat(), "command": cmd,
            "capin_sha256_before": source_before, "run_directory": str(out),
            "training_adapter": str(trainer), "data": str(data)}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n  RESULTS FOLDER: {out}", flush=True)
    print("\n" + "=" * 74, flush=True)
    print("  SECTION 1 — TRAINING LOG (ORIGINAL CAPIN)", flush=True)
    print("=" * 74, flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    logpath = out / "terminal_log.txt"
    try:
        with logpath.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env=env)
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except KeyboardInterrupt:
                child.terminate()
                child.wait()
                raise
            returncode = child.wait()
    except KeyboardInterrupt:
        print("\nTraining interrupted; any existing files and logs remain in", out, file=sys.stderr)
        raise SystemExit(130)
    elapsed = time.monotonic() - t0
    meta.update({"end_time_local": datetime.now().astimezone().isoformat(),
                 "elapsed_seconds": elapsed, "returncode": returncode,
                 "capin_sha256_after": hashlib.sha256(capin.read_bytes()).hexdigest()})
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if meta["capin_sha256_before"] != meta["capin_sha256_after"]:
        print("WARNING: original CAPIN source hash changed during execution!", file=sys.stderr)
    if returncode:
        print(f"\nTraining failed with exit code {returncode}; inspect {logpath}", file=sys.stderr)
        raise SystemExit(returncode)

    print("\n" + "=" * 74, flush=True)
    print("  SECTION 2 — GENERATING READABLE RESULTS", flush=True)
    print("=" * 74, flush=True)
    try:
        render_results(out, args, elapsed)
    except Exception as exc:
        print(f"Training succeeded, but report generation failed: {exc}", file=sys.stderr)
        print(f"Raw experiment outputs are safe in {out}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
