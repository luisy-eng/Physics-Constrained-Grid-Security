#!/usr/bin/env python3
"""Plot all completed IEEE14 CAPIN experiment CSV outputs.

Works with both:
  * train_ieee14_capin_adapted.py (matched Extra Trees feature studies)
  * train_ieee14_original_capin.py / run_ieee14_capin_organized.py
    (original four-learner CAPIN ensemble with an IEEE14 input adapter)

The plotting code never opens the large IEEE14.csv and never retrains a model.
It reads only result CSVs already saved on disk.

Usage from ~/Research/CAPIN:
    python plot_ieee14_experiments.py --results-root ./results
    python plot_ieee14_experiments.py --results-root ./results --show
    python plot_ieee14_experiments.py --results-root ./results --include-smoke
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Save PNG images reliably, even without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BEHAVIORS = ("Step", "Ramp", "Pulse", "Random", "Replay")
FAMILIES = ("Additive", "Deductive", "Combined")
DISPLAY_NAMES = {
    "Raw ML": "Raw ML",
    "Raw + CAPIN-style temporal": "Raw + temporal",
    "Raw + candidate bus balance": "Raw + bus balance",
    "Raw + temporal + bus balance": "Raw + temporal + balance",
}
VALID_METRICS = ("roc_auc", "accuracy", "balanced_accuracy", "recall", "fpr", "precision", "f1")


@dataclass
class Experiment:
    folder: Path
    tag: str
    label: str
    architecture: str
    holdout: str
    holdout_ids: tuple[int, ...]
    metrics: pd.DataFrame
    classes: pd.DataFrame
    manifest: dict


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:75]


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def normalise_id_list(value: object) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(sorted(int(v) for v in value))
    if isinstance(value, str):
        result = []
        for token in value.split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                a, b = (int(x) for x in token.split("-", 1))
                result.extend(range(a, b + 1))
            else:
                result.append(int(token))
        return tuple(sorted(set(result)))
    return ()


def holdout_name(ids: tuple[int, ...]) -> str:
    if not ids:
        return "All attack types included"
    if set(ids) == set(range(21, 31)):
        return "Combined attack family held out (21–30)"
    if set(ids) == {5, 10, 15, 20, 25, 30}:
        return "Replay behavior held out (5, 10, 15, 20, 25, 30)"
    return "Attack IDs held out: " + ",".join(map(str, ids))


def class_behavior(cid: int) -> str:
    return BEHAVIORS[(cid - 1) % 5]


def class_family(cid: int) -> str:
    return FAMILIES[(cid - 1) // 10]


def short_model(name: str) -> str:
    if name in DISPLAY_NAMES:
        return DISPLAY_NAMES[name]
    if name.startswith("Original CAPIN core | "):
        parts = name.split(" | ")
        if len(parts) >= 3:
            mode = {"ieee14": "adapted physics", "original-relay": "original feature builder",
                    "none": "raw inputs"}.get(parts[1], parts[1])
            return f"CAPIN: {mode}, {parts[2]}"
    return name


def read_experiment(folder: Path, include_smoke: bool) -> Optional[Experiment]:
    metrics_path = folder / "model_comparison.csv"
    if not metrics_path.exists():
        return None
    # Do not accidentally include unrelated CAPIN physics tests from results/.
    if "ieee14" not in str(folder).lower():
        return None
    if "smoke" in str(folder).lower() and not include_smoke:
        return None
    try:
        metrics = pd.read_csv(metrics_path)
        classes_file = folder / "per_attack_class_rates.csv"
        classes = (pd.read_csv(classes_file) if classes_file.exists() else
                   pd.DataFrame(columns=["class_id", "samples", "alarm_rate", "configuration"]))
    except (pd.errors.EmptyDataError, OSError) as exc:
        print(f"WARNING: Could not read {folder}: {exc}")
        return None
    required = {"configuration", "evaluation", "roc_auc", "recall"}
    if not required.issubset(metrics.columns):
        print(f"WARNING: Skipping unexpected metric format: {metrics_path}")
        return None
    if "samples" not in classes.columns and "n" in classes.columns:
        classes = classes.rename(columns={"n": "samples"})  # earlier Extra Trees CSV format
    if not {"class_id", "samples"}.issubset(classes.columns):
        print(f"WARNING: No usable per-class data at {folder}; only overall charts will be made")
        classes = pd.DataFrame(columns=["class_id", "samples", "alarm_rate", "configuration"])
    man_path = folder / "experiment_manifest.json"
    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    except (ValueError, OSError):
        manifest = {}

    # Do not silently show small preliminary smoke tests as research results.
    nrows = manifest.get("nrows", manifest.get("rows", 0))
    if not include_smoke and nrows and int(nrows) < 50_000:
        return None

    ids = normalise_id_list(manifest.get("holdout_labels", manifest.get("heldout_labels", [])))
    if not ids:
        # Fall back to the known experiment-folder names if manifest is absent.
        name = folder.name.lower()
        if "replay_holdout" in name:
            ids = (5, 10, 15, 20, 25, 30)
        elif "ieee14_retrain" in name or "combined_holdout" in name:
            ids = tuple(range(21, 31))

    is_original = any(str(v).startswith("Original CAPIN core") for v in metrics["configuration"].dropna())
    architecture = "Original CAPIN four-learner ensemble" if is_original else "CAPIN-inspired Extra Trees"
    if is_original:
        mode = str(manifest.get("physics_mode", "unknown"))
        norm = str(manifest.get("normalization", "unknown"))
        label = f"Full CAPIN — {mode}, {norm}"
    else:
        label = "Extra Trees — " + ("replay holdout" if set(ids) == {5,10,15,20,25,30}
                                   else "combined holdout" if set(ids) == set(range(21,31))
                                   else folder.name)

    for metric in VALID_METRICS + ("fn", "fp", "tn", "tp", "samples", "attack", "normal", "pr_auc"):
        if metric in metrics.columns:
            metrics[metric] = pd.to_numeric(metrics[metric], errors="coerce")
    metrics["configuration"] = metrics["configuration"].astype(str)
    metrics["evaluation"] = metrics["evaluation"].astype(str)

    # Standardize the different per-class CSV schemas.
    classes["class_id"] = pd.to_numeric(classes["class_id"], errors="coerce")
    classes["samples"] = pd.to_numeric(classes["samples"], errors="coerce")
    if "attack_alarm_rate" in classes.columns:
        classes["alarm_rate"] = pd.to_numeric(classes["attack_alarm_rate"], errors="coerce")
    elif "alarm_rate" in classes.columns:
        classes["alarm_rate"] = pd.to_numeric(classes["alarm_rate"], errors="coerce")
    else:
        print(f"WARNING: Skipping classes without alarm rates: {folder}")
        classes = pd.DataFrame(columns=["class_id", "samples", "alarm_rate", "configuration"])
    if "configuration" not in classes.columns:
        configs = metrics["configuration"].unique()
        if len(configs) == 1:
            classes["configuration"] = configs[0]
        else:
            print(f"WARNING: Cannot assign class-level rows to multiple models in {folder}")
            classes = classes.iloc[0:0].copy()
            classes["configuration"] = pd.Series(dtype=str)
    if not classes.empty:
        classes["configuration"] = classes["configuration"].astype(str)
        classes = classes.loc[classes["class_id"].between(0, 30)].copy()
        classes["class_id"] = classes["class_id"].astype(int)
        classes["seen_in_training"] = (classes["seen_in_training"].map(parse_bool)
            if "seen_in_training" in classes.columns else ~classes["class_id"].isin(ids))
        classes["behavior"] = classes["class_id"].apply(lambda i: "Normal" if i == 0 else class_behavior(i))
        classes["family"] = classes["class_id"].apply(lambda i: "Normal" if i == 0 else class_family(i))

    return Experiment(folder, slug(folder.relative_to(folder.anchor).as_posix()), label,
                      architecture, holdout_name(ids), ids, metrics, classes, manifest)


def find_experiments(root: Path, extra_dirs: list[Path], include_smoke: bool) -> list[Experiment]:
    folders: set[Path] = set()
    if root.exists():
        for p in root.rglob("model_comparison.csv"):
            folders.add(p.parent.resolve())
    for p in extra_dirs:
        if p.is_file() and p.name == "model_comparison.csv":
            folders.add(p.parent.resolve())
        elif p.is_dir():
            folders.add(p.resolve())
            for q in p.rglob("model_comparison.csv"):
                folders.add(q.parent.resolve())
    found = [e for d in sorted(folders) if (e := read_experiment(d, include_smoke)) is not None]
    return sorted(found, key=lambda e: ("Extra Trees" not in e.architecture, e.folder.as_posix()))


def prettify_axis(ax, title: str, subtitle: str = "", y_label: str = "Percent"):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=34)
    if subtitle:
        ax.text(0, 1.022, subtitle, transform=ax.transAxes, fontsize=8.5,
                va="bottom", ha="left")
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.20, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def label_bars(ax, bars, digits=2, limit=100.0):
    for rect in bars:
        h = float(rect.get_height())
        if np.isnan(h):
            continue
        if h == 0:
            label = "0%"
        elif h < 0.1:
            label = f"{h:.3f}%"
        else:
            label = f"{h:.{digits}f}%"
        ax.text(rect.get_x() + rect.get_width() / 2,
                min(limit + 1.0, h + max(limit * .015, .02)), label,
                ha="center", va="bottom", fontsize=8, rotation=0)


def simple_bars(names, values, filename, title, subtitle, ylabel="Percent", max_y=105,
                annotate=True):
    fig, ax = plt.subplots(figsize=(max(9, len(names) * 1.95), 5.2))
    x = np.arange(len(names))
    bars = ax.bar(x, values, width=.62)
    ax.set_xticks(x, names, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, max_y)
    prettify_axis(ax, title, subtitle, ylabel)
    if annotate:
        label_bars(ax, bars, limit=max_y)
    fig.tight_layout(pad=1.7)
    fig.savefig(filename, dpi=190, bbox_inches="tight")
    plt.close(fig)


def grouped_bars(names: list[str], group_values: dict[str, list[float]], filename: Path,
                 title: str, subtitle: str, max_y: float = 105, legend_loc: str = "upper left"):
    if not names or not group_values:
        return
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 2.0), 5.7))
    x = np.arange(len(names), dtype=float)
    k = len(group_values)
    width = min(.8 / k, .36)
    for i, (group_name, values) in enumerate(group_values.items()):
        offsets = (i - (k - 1)/2) * width
        bars = ax.bar(x + offsets, values, width=width * .92, label=group_name)
        # Annotate only when there are few bars; avoids clutter with 5*4 bars.
        if len(names) * k <= 12:
            label_bars(ax, bars, limit=max_y)
    ax.set_xticks(x, names, rotation=16, ha="right")
    ax.set_ylim(0, max_y)
    prettify_axis(ax, title, subtitle)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25),
              fontsize=9, frameon=False, ncol=2)
    fig.tight_layout(pad=1.7)
    fig.savefig(filename, dpi=190, bbox_inches="tight")
    plt.close(fig)


def metrics_charts(e: Experiment, out: Path) -> list[Path]:
    made: list[Path] = []
    m = e.metrics.copy()
    m["model"] = m["configuration"].map(short_model)
    all_test = m[m["evaluation"] == "all_test"]
    if not all_test.empty:
        names = all_test["model"].tolist()
        for number, key, title in [("01", "roc_auc", "Overall ROC-AUC"),
                                    ("02", "balanced_accuracy", "Balanced accuracy"),
                                    ("03", "recall", "Overall attack recall")]:
            if key not in all_test:
                continue
            p = out / f"{number}_{key}.png"
            vals = (all_test[key].astype(float) * 100).to_list()
            simple_bars(names, vals, p, title + " — " + e.label,
                        e.holdout + "; current-time labels; full test partition")
            made.append(p)

        if "fn" in all_test and "fp" in all_test:
            fig, ax = plt.subplots(figsize=(max(9, len(names) * 1.95), 5.0))
            xs = np.arange(len(names))
            ax.bar(xs - .20, all_test["fn"], .38, label="Missed attacks (FN)")
            ax.bar(xs + .20, all_test["fp"], .38, label="False alarms (FP)")
            ax.set_xticks(xs, names, rotation=15, ha="right")
            ax.set_ylabel("Number of test samples")
            ax.set_title("Missed attacks and false alarms — " + e.label, loc="left", weight="bold")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=.20)
            ax.set_axisbelow(True)
            fig.tight_layout(pad=1.7)
            p = out / "04_missed_attacks_and_false_alarms.png"
            fig.savefig(p, dpi=190, bbox_inches="tight")
            plt.close(fig)
            made.append(p)

    known = m[m["evaluation"] == "known_attack_types"].set_index("configuration")
    withheld = m[m["evaluation"] == "heldout_attack_types"].set_index("configuration")
    matched = sorted(set(known.index).intersection(withheld.index))
    if matched:
        names = [short_model(k) for k in matched]
        for i, metric in enumerate(["roc_auc", "recall"], start=5):
            if metric not in known or metric not in withheld:
                continue
            p = out / f"{i:02d}_known_vs_heldout_{metric}.png"
            grouped_bars(names, {"Known attacks": (known.loc[matched, metric] * 100).tolist(),
                                 "Held-out attacks": (withheld.loc[matched, metric] * 100).tolist()},
                         p, "Known versus held-out — " + metric.replace("_", " ").upper(),
                         e.label + "; each comparison includes the same normal samples")
            made.append(p)
        if "replay" in e.holdout.lower() and "recall" in withheld:
            p = out / "07_replay_recall_zoom.png"
            vals = (withheld.loc[matched, "recall"] * 100).astype(float).to_list()
            top = max(.05, min(5.0, 1.4 * max(vals, default=0.0)))
            simple_bars(names, vals, p, "Replay recall — enlarged scale", 
                        "ZOOMED y-axis (0 to {:.3f}%); this is NOT a 0–100% plot".format(top),
                        max_y=top)
            made.append(p)
    return made


def aggregate_by_class(e: Experiment, group_key: str) -> pd.DataFrame:
    c = e.classes.loc[e.classes["class_id"] > 0].copy()
    if c.empty:
        return c
    c["detected_estimate"] = c["samples"] * c["alarm_rate"]
    sums = c.groupby(["configuration", group_key], observed=True).agg(
        test_attacks=("samples", "sum"), detected_estimate=("detected_estimate", "sum")
    ).reset_index()
    sums["recall"] = sums["detected_estimate"] / sums["test_attacks"]
    return sums


def class_charts(e: Experiment, out: Path) -> tuple[list[Path], pd.DataFrame, pd.DataFrame]:
    made: list[Path] = []
    if e.classes.empty:
        return made, pd.DataFrame(), pd.DataFrame()
    c = e.classes
    behavior = aggregate_by_class(e, "behavior")
    family = aggregate_by_class(e, "family")
    for number, kind, order, tab in [("08", "behavior", BEHAVIORS, behavior),
                                      ("09", "family", FAMILIES, family)]:
        if tab.empty:
            continue
        models = list(dict.fromkeys(tab["configuration"]))
        groups = {}
        for model in models:
            df = tab[tab["configuration"] == model].set_index(kind)
            groups[short_model(model)] = [(float(df.loc[g, "recall"]) * 100
                                        if g in df.index else 0) for g in order]
        p = out / f"{number}_attack_detection_by_{kind}.png"
        grouped_bars(list(order), groups, p, f"Attack detection by {kind} — {e.label}",
                     "Weighted by class sample counts; replay is the fifth behavior")
        made.append(p)
    # Replay bars can be indistinguishable from zero on the 0–100% chart.
    # Give replay a second, explicitly zoomed plot with the exact rate labels.
    if not behavior.empty:
        replay_rows = behavior[behavior["behavior"] == "Replay"]
        if not replay_rows.empty:
            by_model = replay_rows.set_index("configuration")["recall"] * 100
            names = [short_model(name) for name in by_model.index]
            vals = by_model.to_list()
            zoom = max(0.05, min(10.0, max(vals, default=0) * 1.5))
            p = out / "11_replay_detection_by_model_zoom.png"
            simple_bars(names, vals, p, "Replay attack detection — enlarged scale",
                        f"ZOOMED y-axis (0 to {zoom:.3f}%); weighted across replay labels",
                        max_y=zoom)
            made.append(p)

    data = c[c["class_id"] > 0]
    if data.empty:
        return made, behavior, family
    model_names = list(dict.fromkeys(data["configuration"].tolist()))
    arr = np.full((len(model_names), 30), np.nan)
    for ridx, name in enumerate(model_names):
        sub = data[data["configuration"] == name]
        for _, row in sub.iterrows():
            arr[ridx, int(row["class_id"])-1] = float(row["alarm_rate"]) * 100
    fig, ax = plt.subplots(figsize=(16, max(3.5, 1.4 + len(model_names) * .8)))
    masked = np.ma.masked_invalid(arr)
    img = ax.imshow(masked, aspect="auto", cmap="Greys", vmin=0, vmax=100,
                    interpolation="nearest")
    ids = list(range(1, 31))
    ax.set_xticks(np.arange(30), [f"{i}{'*' if i in e.holdout_ids else ''}" for i in ids])
    ax.set_yticks(np.arange(len(model_names)), [short_model(n) for n in model_names])
    for bound in [9.5, 19.5]:
        ax.axvline(bound, color="gray", linewidth=1, linestyle="--")
    ax.set_xlabel("Attack category ID (* = not in training)")
    ax.set_title("Detection heatmap by attack class — " + e.label, loc="left", weight="bold", pad=14)
    fig.colorbar(img, ax=ax, label="Attack detection rate (%)", shrink=.84)
    fig.tight_layout(pad=1.6)
    p = out / "10_attack_class_heatmap.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    made.append(p)
    return made, behavior, family


def overview_chart(experiments: list[Experiment], out: Path) -> Optional[Path]:
    rows = []
    for e in experiments:
        m = e.metrics.loc[e.metrics["evaluation"] == "all_test"]
        for _, r in m.iterrows():
            rows.append((e, short_model(r["configuration"]), float(r["roc_auc"]) * 100))
    if not rows:
        return None
    if len(rows) > 35:
        print("NOTE: Overview chart limited to first 35 rows to stay legible.")
        rows = rows[:35]
    fig, ax = plt.subplots(figsize=(12.6, max(5.5, .46 * len(rows) + 1.9)))
    names = [f"{e.label}: {n}" for e, n, _ in rows]
    values = [v for _, _, v in rows]
    y = np.arange(len(rows))
    ax.barh(y, values, height=.68)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 104)
    ax.set_xlabel("ROC-AUC (%)")
    ax.set_title("IEEE14 — All experiment results (overall ROC-AUC)", loc="left", weight="bold", pad=36)
    ax.text(0, 1.020, "Separate experiments and architectures; comparisons are descriptive, not paired estimates",
            transform=ax.transAxes, fontsize=8.5)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    for yi, v in zip(y, values):
        ax.text(min(v+1, 103), yi, f"{v:.2f}%", va="center", fontsize=8.5)
    fig.tight_layout(pad=1.4)
    p = out / "00_all_experiments_roc_auc.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return p


def format_metric(x, percent=True):
    if pd.isna(x):
        return "n/a"
    return f"{float(x)*100:.3f}%" if percent else f"{int(x):,}"


def build_index(experiments: list[Experiment], out: Path, chartfiles: dict[str, list[Path]],
                overview: Optional[Path]) -> None:
    body = ["# IEEE14 — Experimental Graphs and Results", "",
            "This summary was generated **from saved experiment CSVs**. It does not retrain models.",
            "", "## Reading the comparisons", "",
            "- **CAPIN-inspired Extra Trees** is not the original CAPIN architecture.",
            "- **Original CAPIN four-learner ensemble** uses XGBoost, Random Forest, Extra Trees, and MLP with IEEE14-adapted inputs.",
            "- Each holdout experiment has a different training set. The known/held-out subsets each include normal samples; their sample counts overlap.",
            "- A high overall ROC-AUC can conceal almost zero replay detection. Check held-out recall and the replay chart.",
            "- Candidate bus-balance features are not certified AC power-flow constraints until measurement signs/units are validated.",
            "- Experiments in `smoke` folders are excluded unless `--include-smoke` is given.", ""]
    if overview:
        body.extend([f"![All experiment ROC-AUC]({overview.name})", ""])
    for i, e in enumerate(experiments, start=1):
        subdir = out / e.tag
        body.extend([f"## {i}. {e.label}", "",
                     f"**Architecture:** {e.architecture}  ",
                     f"**Holdout:** {e.holdout}  ",
                     f"**Source:** `{e.folder}`", "",
                     "| Model | Evaluation | Samples | ROC-AUC | Balanced accuracy | Recall | FPR | Missed attacks | False alarms |",
                     "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for _, r in e.metrics.iterrows():
            body.append("| " + " | ".join([
                short_model(r["configuration"]), str(r["evaluation"]),
                f"{int(r['samples']):,}" if "samples" in r and pd.notna(r["samples"]) else "n/a",
                format_metric(r.get("roc_auc")), format_metric(r.get("balanced_accuracy")),
                format_metric(r.get("recall")), format_metric(r.get("fpr")),
                format_metric(r.get("fn"), False), format_metric(r.get("fp"), False)]) + " |")
        body.append("")
        for p in chartfiles.get(e.tag, []):
            body.append(f"- [{p.stem.replace('_', ' ')}]({e.tag}/{p.name})")
        body.append("")
    body.extend(["## Source and reproducibility notes", "",
                 "- Keep your original `results/ieee14_retrain`, `results/ieee14_replay_holdout` and `results/ieee14_capin_organized` folders intact.",
                 "- The graphs are based on the `model_comparison.csv` and `per_attack_class_rates.csv` files from each run.",
                 "- `attack_detection_by_behavior.csv` and `attack_detection_by_family.csv` summarize weighted per-class alarm rates.",
                 "- Models lacking a held-out evaluation are not assigned an invented held-out score.", ""])
    (out / "RESULTS_GRAPH_INDEX.md").write_text("\n".join(body), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--results-root", default="./results", help="Root containing IEEE14 result folders")
    ap.add_argument("--out-dir", default="./results/ieee14_all_graphs", help="Folder for graphs and summaries")
    ap.add_argument("--extra-dir", action="append", default=[], help="Additional experiment folder (repeatable)")
    ap.add_argument("--include-smoke", action="store_true", help="Include small smoke tests")
    ap.add_argument("--show", action="store_true", help="Open the output folder on macOS when finished")
    args = ap.parse_args()

    root = Path(args.results_root).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve()
    experiments = find_experiments(root, [Path(s) for s in args.extra_dir], args.include_smoke)
    print(f"Found {len(experiments)} completed IEEE14 result folder(s) in {root}")
    if not experiments:
        print("No matching experiments found. Expected at least one result folder with:")
        print("  model_comparison.csv\n  per_attack_class_rates.csv")
        print("Try: --extra-dir /path/to/your/experiment_folder")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    chartfiles: dict[str, list[Path]] = {}
    all_metrics = []
    all_beh = []
    all_fam = []
    seen_tags = set()
    for i, e in enumerate(experiments, 1):
        # Avoid collisions if users happened to use folder paths with equal slug.
        e.tag = f"{i:02d}_{slug(e.folder.name)}"
        if e.tag in seen_tags:
            raise RuntimeError(f"Repeated experiment tag: {e.tag}")
        seen_tags.add(e.tag)
        subout = out / e.tag
        subout.mkdir(parents=True, exist_ok=True)
        print(f"  [{i}/{len(experiments)}] {e.label} — {e.folder}")
        charts = metrics_charts(e, subout)
        class_figs, beh, fam = class_charts(e, subout)
        charts.extend(class_figs)
        chartfiles[e.tag] = charts
        for _, r in e.metrics.iterrows():
            record = r.to_dict()
            record.update(experiment=e.label, architecture=e.architecture,
                          holdout=e.holdout, source_folder=str(e.folder))
            all_metrics.append(record)
        if not beh.empty:
            beh.insert(0, "experiment", e.label)
            all_beh.append(beh)
        if not fam.empty:
            fam.insert(0, "experiment", e.label)
            all_fam.append(fam)
        print(f"     {len(charts)} charts")
    overview = overview_chart(experiments, out)
    pd.DataFrame(all_metrics).to_csv(out / "ALL_IEEE14_METRICS.csv", index=False)
    if all_beh:
        pd.concat(all_beh, ignore_index=True).to_csv(out / "attack_detection_by_behavior.csv", index=False)
    if all_fam:
        pd.concat(all_fam, ignore_index=True).to_csv(out / "attack_detection_by_family.csv", index=False)
    build_index(experiments, out, chartfiles, overview)
    total = sum(len(x) for x in chartfiles.values()) + (overview is not None)
    print(f"\nSaved {total} graphs to: {out}")
    print(f"Summary: {out / 'RESULTS_GRAPH_INDEX.md'}")
    print(f"All metrics: {out / 'ALL_IEEE14_METRICS.csv'}")
    if args.show:
        import subprocess
        import sys
        if sys.platform == "darwin":
            subprocess.run(["open", str(out)], check=False)
        else:
            print("--show is supported on macOS; open the output folder manually.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
