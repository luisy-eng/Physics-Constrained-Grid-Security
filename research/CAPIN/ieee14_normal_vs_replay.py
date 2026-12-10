#!/usr/bin/env python3
"""IEEE14 normal-vs-replay distinguishability study.

Purpose: determine whether class 0 and replay classes [5,10,15,20,25,30]
can be separated using the measurements already supplied in IEEE14.csv.

This is a dedicated diagnostic Extra Trees experiment, NOT the original
CAPIN ensemble, and NOT evidence of authenticated or verified AC physics.

Design:
- Sort the complete 500k-row timeline chronologically, THEN split into
  70% train / 15% validation / 15% test with a >=3-row embargo.
- Only AFTER splitting, select normal (0) and replay (5,10,15,20,25,30)
  for supervised training/evaluation; no other attack labels are treated as normal.
- All feature imputation is fitted on the training partition only.
- Select a threshold from normal VALIDATION data at a target false alarm rate.
- Evaluate both all eligible held-out observations and a clean-history subset.
- Never include label or timestamp as a prediction feature.

Requires numpy, pandas, scikit-learn, matplotlib; scipy is not required.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve)

REPLAY_IDS = (5, 10, 15, 20, 25, 30)
FLOW_RE = re.compile(r"^Flow_(\d+)_(\d+)_t-(\d+)$")
INJ_RE = re.compile(r"^Inj_(\d+)_t-(\d+)$")


def feature_schema(columns):
    """Check the IEEE14 four-lag layout; return indices in input column order."""
    keys = {}
    flows = []
    injections = []
    for c in columns:
        mf, mi = FLOW_RE.fullmatch(c), INJ_RE.fullmatch(c)
        if mf:
            a, b, lag = map(int, mf.groups())
            keys[(f"Flow_{a}_{b}", lag)] = c
            if lag == 0:
                flows.append((a, b, c))
        elif mi:
            b, lag = map(int, mi.groups())
            keys[(f"Inj_{b}", lag)] = c
            if lag == 0:
                injections.append((b, c))
    roots = [c.rsplit('_t-', 1)[0] for c in columns if c.endswith('_t-0')]
    if len(flows) != 20 or len(injections) != 13 or len(roots) != 33:
        raise ValueError("Expected 20 flow and 13 bus-injection columns at t-0")
    if set(roots) != {root for root, lag in keys}:
        raise ValueError("Column roots differ across lags")
    lag_cols = {}
    for lag in range(4):
        cols = [keys.get((root, lag)) for root in roots]
        if any(c is None for c in cols):
            raise ValueError(f"Missing some t-{lag} columns")
        lag_cols[lag] = cols
    all_cols = [c for lag in range(4) for c in lag_cols[lag]]
    if len(set(all_cols)) != 132:
        raise ValueError("Expected exactly 132 unique flow/injection features")
    return lag_cols, flows, injections, all_cols


def timeline_split(n, purge=3):
    """Split before class selection, with a gap on each side of boundaries."""
    a = int(0.70 * n)
    b = int(0.85 * n)
    train = np.arange(0, a - purge, dtype=np.int32)
    validation = np.arange(a + purge, b - purge, dtype=np.int32)
    test = np.arange(b + purge, n, dtype=np.int32)
    if min(map(len, [train, validation, test])) < 20:
        raise ValueError("Not enough chronologically separated rows")
    return train, validation, test


def clean_history_indicator(labels):
    """True only if each of the preceding three timeline rows is normal."""
    out = np.zeros(len(labels), dtype=bool)
    if len(labels) > 3:
        out[3:] = ((labels[2:-1] == 0) & (labels[1:-2] == 0) &
                   (labels[:-3] == 0))
    return out


def make_features(raw, lag_cols, flows, injections, all_cols):
    """Build matched configurations and a provisional signed-balance proxy."""
    colpos = {c: i for i, c in enumerate(all_cols)}
    lag_data = {lag: raw[:, [colpos[c] for c in lag_cols[lag]]]
                for lag in range(4)}
    roots = [c.rsplit('_t-', 1)[0] for c in lag_cols[0]]
    fpos = [i for i, root in enumerate(roots) if root.startswith('Flow_')]
    ipos = [i for i, root in enumerate(roots) if root.startswith('Inj_')]
    current = lag_data[0].astype(np.float32, copy=False)
    history = np.hstack([lag_data[lag] for lag in range(4)]).astype(np.float32)

    tnames = []
    tcols = []
    for lag in (1, 2, 3):
        diff = current - lag_data[lag]
        tcols.append(diff)
        tnames += [f'{r}_delta_t0_t{lag}' for r in roots]
        for label, ix in [('flow', fpos), ('injection', ipos)]:
            tcols.append(np.mean(np.abs(diff[:, ix]), axis=1, keepdims=True))
            tnames.append(f'{label}_mean_abs_delta_t0_t{lag}')
            tcols.append(np.max(np.abs(diff[:, ix]), axis=1, keepdims=True))
            tnames.append(f'{label}_max_abs_delta_t0_t{lag}')
    temporal = np.hstack(tcols).astype(np.float32)

    # Candidate sign-based flow/injection balance (not independently verified AC physics).
    buses = [b for b, _ in injections]
    bus_id = {b: j for j, b in enumerate(buses)}
    inc = np.zeros((len(buses), len(flows)), dtype=np.float32)
    flow_index = {c: i for i, (_, _, c) in enumerate(flows)}
    for a, b, c in flows:
        j = flow_index[c]
        if a in bus_id:
            inc[bus_id[a], j] += 1.0
        if b in bus_id:
            inc[bus_id[b], j] -= 1.0
    sorted_flows = [roots.index(c.rsplit('_t-', 1)[0]) for _, _, c in flows]
    sorted_injs = [roots.index(c.rsplit('_t-', 1)[0]) for _, c in injections]
    pnames = []
    pcols = []
    for lag in range(4):
        m = lag_data[lag]
        branch = m[:, sorted_flows]
        injected = m[:, sorted_injs]
        residual = injected - branch @ inc.T
        denom = (np.abs(injected) + np.abs(branch) @ np.abs(inc.T) + 0.05)
        relative = np.abs(residual) / denom
        pcols.extend([residual, relative,
                      np.mean(np.abs(residual), axis=1, keepdims=True),
                      np.max(np.abs(residual), axis=1, keepdims=True)])
        pnames += ([f'bus_{bus}_signed_balance_t{lag}' for bus in buses] +
                   [f'bus_{bus}_relative_balance_t{lag}' for bus in buses] +
                   [f'balance_mean_absolute_t{lag}', f'balance_max_absolute_t{lag}'])
    physics = np.hstack(pcols).astype(np.float32)

    return {
        'Current only (t0)': (current, list(roots)),
        'Four-step history': (history, [f'{r}_t{lag}' for lag in range(4) for r in roots]),
        'History + temporal changes':
            (np.hstack([history, temporal]).astype(np.float32),
             [f'{r}_t{lag}' for lag in range(4) for r in roots] + tnames),
        'History + temporal + candidate balance':
            (np.hstack([history, temporal, physics]).astype(np.float32),
             [f'{r}_t{lag}' for lag in range(4) for r in roots] + tnames + pnames),
    }


def train_only_impute(arr, train_indices):
    """Replace nonfinite values by training-only column medians if needed."""
    if np.isfinite(arr).all():
        return arr
    out = np.array(arr, copy=True)
    good = np.where(np.isfinite(out[train_indices]), out[train_indices], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(good, axis=0)
    med = np.where(np.isfinite(med), med, 0).astype(np.float32)
    rows, cols = np.where(~np.isfinite(out))
    out[rows, cols] = med[cols]
    return out


def threshold_at_fpr(normal_validation_scores, fpr_target):
    """Use validation normal scores only. Ties are treated conservatively."""
    if len(normal_validation_scores) == 0:
        raise ValueError('Validation has no normal samples')
    quantile = float(np.quantile(normal_validation_scores, 1.0 - fpr_target))
    return float(np.nextafter(quantile, np.inf))


def evaluate(config, subset, labels, probabilities, threshold):
    pred = (probabilities >= threshold).astype(np.int8)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(labels, pred, labels=[0, 1]).ravel()]
    has_both = len(np.unique(labels)) == 2
    return dict(configuration=config, evaluation=subset, n=int(len(labels)),
                n_normal=int(np.sum(labels == 0)), n_replay=int(np.sum(labels == 1)),
                replay_prevalence=round(float(np.mean(labels)), 6) if len(labels) else None,
                accuracy=round(float(accuracy_score(labels, pred)), 6) if len(labels) else None,
                balanced_accuracy=round(float(balanced_accuracy_score(labels, pred)), 6) if has_both else None,
                roc_auc=round(float(roc_auc_score(labels, probabilities)), 6) if has_both else None,
                average_precision=round(float(average_precision_score(labels, probabilities)), 6) if has_both else None,
                precision=round(float(precision_score(labels, pred, zero_division=0)), 6),
                recall=round(float(recall_score(labels, pred, zero_division=0)), 6),
                fpr=round(fp / max(tn + fp, 1), 6), tn=tn, fp=fp, fn=fn, tp=tp,
                threshold=round(float(threshold), 9))


def exact_overlap_stats(z0, classes):
    """Count same complete t0 vectors in both normal and replay groups.

    Uses exact float32 equality; no temporal alignment or proof of spoofing.
    """
    normal = np.ascontiguousarray(z0[classes == 0])
    replay = np.ascontiguousarray(z0[np.isin(classes, REPLAY_IDS)])
    if not len(normal) or not len(replay):
        return {}
    dt = np.dtype((np.void, normal.shape[1] * normal.dtype.itemsize))
    n = normal.view(dt).ravel()
    r = replay.view(dt).ravel()
    un = np.unique(n)
    match = np.isin(r, un)
    return dict(n_normal=len(normal), n_replay=len(replay),
                replay_vectors_exactly_equal_to_a_normal_vector=int(np.sum(match)),
                replay_fraction_exactly_equal_to_a_normal_vector=float(np.mean(match)),
                unique_normal_vectors=int(len(un)),
                unique_replay_vectors=int(len(np.unique(r))),
                note='Exact float32 vector equality across groups, not a temporal replay-origin test')


def maybe_figure(out, metrics, scores, test_y, perclass):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib unavailable; CSV results saved but graphs skipped', flush=True)
        return
    fig_dir = out / 'charts'
    fig_dir.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(metrics)
    rows = d[d.evaluation == 'all_test']
    names = rows.configuration.to_list()
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x, rows.roc_auc.to_numpy(dtype=float) * 100)
    ax.axhline(50, color='gray', ls='--', lw=1, label='Chance (50%)')
    ax.set_xticks(x, [n.replace(' + ', '\n+ ') for n in names], rotation=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel('ROC-AUC (%)')
    ax.set_title('IEEE14: Normal versus replay — independent chronological test')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / '01_roc_auc.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x, rows.recall.to_numpy(dtype=float) * 100)
    ax.set_xticks(x, [n.replace(' + ', '\n+ ') for n in names], rotation=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Replay detection at validation-calibrated false alarm target (%)')
    ax.set_title('IEEE14: Replay recall at fixed false-alarm target')
    fig.tight_layout()
    fig.savefig(fig_dir / '02_replay_detection.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, p in scores.items():
        if len(np.unique(test_y)) == 2:
            fpr, tpr, _ = roc_curve(test_y, p)
            auc = roc_auc_score(test_y, p)
            ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=1.7)
    ax.plot([0, 1], [0, 1], '--', label='Chance', color='gray')
    ax.set(xlabel='False-positive rate', ylabel='Replay recall',
           title='ROC curves: normal versus replay', xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / '03_roc_curves.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    for name, p in scores.items():
        if len(np.unique(test_y)) == 2:
            precision, recall, _ = precision_recall_curve(test_y, p)
            ax.plot(recall, precision, label=name, linewidth=1.6)
    ax.axhline(float(np.mean(test_y)), color='gray', ls='--',
               label=f'No-skill precision ({np.mean(test_y):.2%})')
    ax.set(xlabel='Replay recall', ylabel='Precision',
           title='Precision–recall curves: normal versus replay')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / '04_precision_recall.png', dpi=180)
    plt.close(fig)

    best = rows.sort_values('roc_auc', ascending=False).iloc[0].configuration
    prob = scores[best]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.hist(prob[test_y == 0], bins=40, density=True, alpha=.55, label='Normal')
    ax.hist(prob[test_y == 1], bins=40, density=True, alpha=.55, label='Replay')
    ax.set(xlabel='Predicted probability of replay', ylabel='Density',
           title=f'Score distributions — {best}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / '05_probability_overlap.png', dpi=180)
    plt.close(fig)

    best_per = perclass[perclass.configuration == best]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    items = best_per[best_per.class_id != 0].sort_values('class_id')
    if len(items):
        ax.bar(items.class_id.astype(str), items.replay_recall.to_numpy(dtype=float) * 100)
        ax.set_ylim(0, 100)
        ax.set(xlabel='Replay label ID', ylabel='Replay recall (%)',
               title=f'Per-category replay detection — {best}')
        fig.tight_layout()
        fig.savefig(fig_dir / '06_replay_by_class.png', dpi=180)
    plt.close(fig)


def run(args):
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    print('IEEE14 normal-vs-replay diagnostic benchmark', flush=True)
    print('Reading header...', flush=True)
    header = pd.read_csv(args.data, nrows=0).columns.tolist()
    if 'Timestamp' not in header or 'label_multi' not in header:
        raise ValueError('Missing Timestamp / label_multi')
    lag_cols, flows, injections, cols = feature_schema(header)
    dtype = {c: 'float32' for c in cols}
    dtype['label_multi'] = 'int16'
    print('Loading 132 numerical columns as float32...', flush=True)
    df = pd.read_csv(args.data, usecols=['Timestamp', 'label_multi'] + cols,
                     dtype=dtype, low_memory=False)
    timestamps = pd.to_datetime(df.Timestamp, dayfirst=True, errors='raise')
    order = np.argsort(timestamps.to_numpy(), kind='stable')
    dates = timestamps.iloc[order].reset_index(drop=True)
    labels = df.label_multi.to_numpy(dtype=np.int16)[order]
    raw = df[cols].to_numpy(dtype=np.float32, copy=True)[order]
    del df
    total = len(labels)
    print(f'Loaded {total:,} rows; {len(cols)} measurements; {dates.iloc[0]} to {dates.iloc[-1]}', flush=True)
    if args.max_rows and args.max_rows < total:
        # Consecutive prefix retains the original adjacent histories; spaced sampling would not.
        raw, labels, dates = raw[:args.max_rows], labels[:args.max_rows], dates.iloc[:args.max_rows]
        total = len(labels)
        print(f'SMOKE MODE: using first {total:,} sequential rows', flush=True)
    other = ~np.isin(labels, [0, *REPLAY_IDS])
    keep = ~other
    if not np.any(labels == 0) or not np.any(np.isin(labels, REPLAY_IDS)):
        raise ValueError('Dataset must contain label 0 and at least one replay class')
    tr_all, va_all, te_all = timeline_split(total, args.purge)
    tr = tr_all[keep[tr_all]]
    va = va_all[keep[va_all]]
    te = te_all[keep[te_all]]
    y_all = np.isin(labels, REPLAY_IDS).astype(np.int8)
    for name, ix in [('train', tr), ('validation', va), ('test', te)]:
        normal = int(np.sum(labels[ix] == 0))
        replay = int(np.sum(y_all[ix]))
        print(f'  {name}: {len(ix):,} eligible rows, normal={normal:,}, replay={replay:,}', flush=True)
        if min(normal, replay) < 20:
            raise ValueError(f'{name} has too few normal or replay examples')
    clean = clean_history_indicator(labels)
    print(f'  test with clean previous three observations: {int(np.sum(clean[te])):,} / {len(te):,}', flush=True)
    x0 = raw[:, [cols.index(c) for c in lag_cols[0]]]
    exact = exact_overlap_stats(x0[te], labels[te])
    print('  exact current-vector replay/normal duplicates in TEST:',
          exact.get('replay_vectors_exactly_equal_to_a_normal_vector'), flush=True)

    # Work only on eligible rows: the embedded lag columns already retain the
    # original complete timeline, including excluded attack measurements.
    eligible = np.flatnonzero(keep)
    to_local = np.full(total, -1, dtype=np.int32)
    to_local[eligible] = np.arange(len(eligible), dtype=np.int32)
    tr_loc, va_loc, te_loc = to_local[tr], to_local[va], to_local[te]
    print(f'Building features for {len(eligible):,} eligible observations...', flush=True)
    selected_raw = raw[eligible]
    del raw
    feature_sets = make_features(selected_raw, lag_cols, flows, injections, cols)
    del selected_raw
    rows = []
    perclass = []
    importances = []
    test_scores = {'source_row': te, 'timestamp': dates.iloc[te].astype(str).to_numpy(),
                   'label_multi': labels[te], 'is_replay': y_all[te],
                   'previous_3_normal': clean[te]}
    curves = {}
    for i, (name, (z, fnames)) in enumerate(feature_sets.items(), start=1):
        print(f'\n[{i}/{len(feature_sets)}] {name}: {z.shape[1]} features', flush=True)
        z = train_only_impute(z, tr_loc)
        clf = ExtraTreesClassifier(n_estimators=args.n_estimators,
                                   class_weight='balanced', min_samples_leaf=2,
                                   max_features=0.75, n_jobs=args.workers,
                                   random_state=args.seed)
        clf.fit(z[tr_loc], y_all[tr])
        p_val = clf.predict_proba(z[va_loc])[:, 1]
        threshold = threshold_at_fpr(p_val[y_all[va] == 0], args.target_fpr)
        p_test = clf.predict_proba(z[te_loc])[:, 1]
        curves[name] = p_test
        test_scores[f'prob_{i}_replay'] = p_test.astype(np.float32)
        test_mask = np.ones(len(te), dtype=bool)
        for subset, mask in [('all_test', test_mask),
                             ('clean_history_test', clean[te])]:
            if not np.any(mask):
                continue
            rr = evaluate(name, subset, y_all[te][mask], p_test[mask], threshold)
            rows.append(rr)
            print(f' {subset:19} AUC={rr["roc_auc"]} '
                  f'PR-AUC={rr["average_precision"]} '
                  f'replay recall={rr["recall"]} '
                  f'FPR={rr["fpr"]} '
                  f'(TP={rr["tp"]}, FN={rr["fn"]}, FP={rr["fp"]})', flush=True)
        for lab in [0, *REPLAY_IDS]:
            mask = labels[te] == lab
            if np.any(mask):
                perclass.append(dict(configuration=name, class_id=lab,
                                     type='normal' if lab == 0 else 'replay',
                                     n=int(np.sum(mask)),
                                     replay_recall=float(np.mean(p_test[mask] >= threshold))
                                     if lab else np.nan,
                                     false_alarm_rate=float(np.mean(p_test[mask] >= threshold))
                                     if lab == 0 else np.nan))
        scores = np.asarray(clf.feature_importances_, dtype=float)
        top = np.argsort(scores)[-25:][::-1]
        importances.extend(dict(configuration=name, rank=j + 1, feature=fnames[k],
                                importance=float(scores[k])) for j, k in enumerate(top))
        del z, clf, p_val, p_test

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / 'model_comparison.csv', index=False)
    perdf = pd.DataFrame(perclass)
    perdf.to_csv(output / 'replay_by_class.csv', index=False)
    pd.DataFrame(importances).to_csv(output / 'top_feature_importance.csv', index=False)
    pd.DataFrame(test_scores).to_csv(output / 'test_scores.csv', index=False)
    overlap = {'test_exact_current_vector_overlap': exact}
    (output / 'overlap_diagnostics.json').write_text(json.dumps(overlap, indent=2))
    manifest = dict(experiment='IEEE14 normal vs replay only; all other attacks excluded from fit/eval',
                    dataset=str(args.data), total_rows=total,
                    original_labels={str(int(k)): int(v) for k, v in
                                     zip(*np.unique(labels, return_counts=True))},
                    time_begin=str(dates.iloc[0]), time_end=str(dates.iloc[-1]),
                    chronological_split='70/15/15 of ALL timeline BEFORE label filtering',
                    purge_rows_each_boundary=args.purge,
                    selected_labels=[0, *REPLAY_IDS],
                    train_normal=int(np.sum(labels[tr] == 0)),
                    train_replay=int(np.sum(y_all[tr])),
                    validation_normal=int(np.sum(labels[va] == 0)),
                    validation_replay=int(np.sum(y_all[va])),
                    test_normal=int(np.sum(labels[te] == 0)),
                    test_replay=int(np.sum(y_all[te])),
                    normal_test_with_prior_attack=int(np.sum((labels[te] == 0) & ~clean[te])),
                    replay_test_with_prior_attack=int(np.sum((y_all[te] == 1) & ~clean[te])),
                    seed=args.seed, classifier='ExtraTreesClassifier',
                    n_estimators=args.n_estimators, n_jobs=args.workers,
                    target_validation_fpr=args.target_fpr,
                    feature_configurations={name:len(vals[1]) for name, vals in feature_sets.items()},
                    limitations=['No independent uncompromised measurement',
                                 'Candidate incidence balance not validated full AC physics',
                                 'Replay-generation procedure not independently verified',
                                 'Chronological split prevents cross-split overlap, not shared history within a split',
                                 'No assumption that normal rows have all-normal historical windows'])
    (output / 'experiment_manifest.json').write_text(json.dumps(manifest, indent=2))
    maybe_figure(output, rows, curves, y_all[te], perdf)
    best = comparison[comparison.evaluation == 'all_test'].sort_values('roc_auc', ascending=False).iloc[0]
    summary = f'''# IEEE14: Can we distinguish NORMAL vs REPLAY from the measured data?\n\n'''
    summary += f'''- Dataset rows read: {total:,}\n- Training labels: 0 vs {list(REPLAY_IDS)} only\n- Chronological partitions: 70% / 15% / 15%, with {args.purge}-row gaps\n- Held-out normal samples: {int(np.sum(y_all[te] == 0)):,}\n- Held-out replay samples: {int(np.sum(y_all[te] == 1)):,}\n- Primary decision threshold: validation NORMAL {100*args.target_fpr:.1f}% false alarm budget\n- Best test ROC-AUC: **{best.roc_auc:.4f}** ({best.configuration})\n- That model's replay recall: **{100*best.recall:.2f}%**, actual test FPR **{100*best.fpr:.2f}%**\n\n'''
    summary += '''## Interpretation\nROC-AUC near 0.5 indicates little ranking separation; larger values indicate some measurable discrimination.\nCompare recall **at the same validation-calibrated false-alarm budget**, not only ordinary accuracy.\nCompare clean-history_test with all_test to assess whether attack-containing past windows matter.\nCheck exact overlap results, but lack of exact matches does not rule out approximate or partial replays.\nThis is a dedicated Extra Trees diagnostic, not the original full CAPIN ensemble.\nCandidate bus-balance features are not verified AC conservation equations.\n\n'''
    summary += '## Files\nmodel_comparison.csv, replay_by_class.csv, top_feature_importance.csv, test_scores.csv, overlap_diagnostics.json, experiment_manifest.json, charts/*.png\n'
    (output / 'RESULTS_SUMMARY.md').write_text(summary)
    print('\nRESULTS SAVED:', output, flush=True)
    print(f'BEST ROC-AUC: {best.configuration}: {best.roc_auc:.5f}', flush=True)
    return comparison


def self_test():
    assert timeline_split(300, 3)[0][-1] < timeline_split(300, 3)[1][0] - 3
    a = np.array([0, 5, 0, 0, 0, 10, 0, 0], dtype=int)
    ch = clean_history_indicator(a)
    assert not bool(ch[4])
    assert bool(ch[5]) and not bool(ch[6]) and not bool(ch[7])
    assert not bool(ch[3])
    assert threshold_at_fpr(np.array([0.1,0.2,0.3,0.4]), .25) > .3
    cols = (['Timestamp'] +
            [f'Flow_{a}_{b}_t-{lag}' for lag in range(4) for a,b in
             [(1,2),(1,5),(2,3),(2,4),(2,5),(3,4),(4,5),(4,7),(4,9),(5,6),
              (6,11),(6,12),(6,13),(7,8),(7,9),(9,10),(9,14),(10,11),(12,13),(13,14)]] +
            [f'Inj_{b}_t-{lag}' for lag in range(4) for b in range(2,15)] + ['label_multi'])
    # Reordering is permitted as long as every lag shares the same roots.
    lag_cols, flows, injections, feat = feature_schema(cols)
    synthetic = np.random.default_rng(2026).normal(size=(30, len(feat))).astype(np.float32)
    modes = make_features(synthetic,lag_cols,flows,injections,feat)
    assert len(modes) == 4
    for name,(arr,names) in modes.items():
        assert arr.shape == (30,len(names)),(name,arr.shape,len(names))
    z = np.array([[1.,2.],[1.,2.],[3.,4.]], dtype=np.float32)
    ov = exact_overlap_stats(z, np.array([0,5,5]))
    assert ov['replay_vectors_exactly_equal_to_a_normal_vector'] == 1
    print('SELF-TEST PASSED: label logic, embargo, features and vector matching')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data_external/IEEE14/IEEE14.csv')
    parser.add_argument('--out_dir', default='results/ieee14_normal_vs_replay')
    parser.add_argument('--n-estimators', type=int, default=60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--purge', type=int, default=3)
    parser.add_argument('--target-fpr', type=float, default=0.05,
                        help='Desired validation normal false-alarm rate (0 to 1)')
    parser.add_argument('--max-rows', type=int, default=0,
                        help='Smoke test: use first N sequential rows; zero = entire dataset')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (0 < args.target_fpr < 1):
        parser.error('--target-fpr must be between 0 and 1')
    run(args)


if __name__ == '__main__':
    main()
