#!/usr/bin/env python3
"""IEEE14 replay detection with causal history up to 200 prior observations.

Separate normal-vs-replay ExtraTrees benchmark, NOT the unchanged original CAPIN.
All features use the current/past electrical measurements; no future labels or
future measurements are used. Chronological splitting occurs before label filtering.

Expected labels: normal 0; replay 5,10,15,20,25,30. Other attacks remain in the
causal observation stream but are excluded from supervised fit/evaluation.

Usage:
 python ieee14_long_history_replay.py --self-test
 python -u ieee14_long_history_replay.py --data data_external/IEEE14/IEEE14.csv \
  --lookback 200 --n-estimators 60 --workers 4 \
  --out-dir results/ieee14_long_history_replay
"""
from __future__ import annotations

import argparse
import json
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             accuracy_score, balanced_accuracy_score, recall_score,
                             precision_score, roc_curve)

REPLAY_IDS = (5, 10, 15, 20, 25, 30)


def read_ieee14(path: Path, max_rows: int):
    """Read from CSV or a ZIP containing IEEE14.csv; preserve full t0 precision."""
    if path.suffix.lower() == '.zip':
        z = zipfile.ZipFile(path)
        members = [m for m in z.namelist() if m.lower().endswith('.csv') and not m.startswith('__MACOSX/')]
        if len(members) != 1:
            raise ValueError(f'Expected exactly one .csv inside ZIP; found {members}')
        f = z.open(members[0])
    else:
        z, f = None, path
    try:
        h = pd.read_csv(f, nrows=0).columns.tolist()
        if z is not None:
            f.close()
            f = z.open(members[0])
        roots = [c.removesuffix('_t-0') for c in h if c.endswith('_t-0')]
        if len(roots) != 33 or len(set(roots)) != 33:
            raise ValueError(f'Expected 33 t-0 flow/injection columns, found {len(roots)}')
        cols = [f'{root}_t-{t}' for t in range(4) for root in roots]
        missing = set(cols + ['Timestamp','label_multi']) - set(h)
        if missing:
            raise ValueError(f'CSV is missing fields {missing}')
        dtype = {c: ('float64' if c.endswith('_t-0') else 'float32') for c in cols}
        dtype['label_multi'] = 'int16'
        df = pd.read_csv(f, usecols=['Timestamp','label_multi',*cols], dtype=dtype,
                         nrows=max_rows or None, low_memory=False)
    finally:
        if z is not None:
            f.close(); z.close()
    d = pd.to_datetime(df['Timestamp'], dayfirst=True, errors='raise')
    if d.is_monotonic_increasing:
        order = np.arange(len(df))
    else:
        order = np.argsort(d.to_numpy(), kind='stable')
    labels = df['label_multi'].to_numpy(dtype=np.int16)[order]
    x0_64 = np.ascontiguousarray(df[[f'{r}_t-0' for r in roots]].to_numpy(dtype=np.float64)[order])
    history4 = np.ascontiguousarray(df[cols].to_numpy(dtype=np.float32)[order])
    stamps = d.iloc[order].reset_index(drop=True)
    return labels, x0_64, history4, stamps, roots


def exact_prior_age(x: np.ndarray) -> np.ndarray:
    """Age (in row steps) of most recent identical earlier full snapshot.

    Hashing never uses labels. Check full float64 array equality for any match.
    -1 means no earlier exact match. Hash collisions are treated as error.
    """
    if x.dtype != np.float64 or x.ndim != 2:
        raise ValueError('Exact-match lookup requires a float64 N-by-D matrix')
    h = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(dtype=np.uint64)
    ages = np.full(len(x), -1, dtype=np.int32)
    last_seen: dict[int, int] = {}
    for i, v in enumerate(h):
        k = int(v)
        j = last_seen.get(k)
        if j is not None:
            if not np.array_equal(x[i], x[j], equal_nan=True):
                raise RuntimeError(f'Hash collision at observations {j} and {i}')
            ages[i] = i - j
        last_seen[k] = i
    return ages


def rolling_long_stats(x0: np.ndarray, roots: list[str], windows: list[int]):
    """Summaries of current snapshot vs past window means, never including t0.

    For 30 and 200 (or smallest/largest user windows), include per-channel
    deviations to permit a supervised classifier to learn long-term drift.
    """
    n, d = x0.shape
    flow_ix = np.array([i for i,r in enumerate(roots) if r.startswith('Flow_')], dtype=np.int32)
    inj_ix = np.array([i for i,r in enumerate(roots) if r.startswith('Inj_')], dtype=np.int32)
    if len(flow_ix) != 20 or len(inj_ix) != 13:
        raise ValueError('Expected 20 flows and 13 bus injections')
    # Cumulated float64 values avoid drift from summing 200 samples in float32.
    xx = np.where(np.isfinite(x0), x0, 0).astype(np.float64, copy=False)
    prefix = np.empty((n+1, d), dtype=np.float64)
    prefix[0] = 0
    np.cumsum(xx, axis=0, dtype=np.float64, out=prefix[1:])
    idx = np.arange(n)
    cols = []
    names = []
    detailed_windows = {windows[0], windows[-1]}
    if 30 in windows:
        detailed_windows.add(30)
    for w in windows:
        start = np.maximum(idx - w, 0)
        count = np.maximum(idx - start, 1)
        mean = (prefix[idx] - prefix[start]) / count[:, None]
        delta = xx - mean
        for label, sel in [('flow',flow_ix),('injection',inj_ix)]:
            a = np.abs(delta[:, sel])
            cols.extend([a.mean(axis=1,keepdims=True), a.max(axis=1,keepdims=True)])
            names.extend([f'{label}_mean_deviation_from_prior_{w}',
                          f'{label}_max_deviation_from_prior_{w}'])
        if w in detailed_windows:
            cols.append(delta.astype(np.float32))
            names.extend([f'{root}_deviation_from_prior_mean_{w}' for root in roots])
    return np.hstack(cols).astype(np.float32), names


def exact_match_features(ages: np.ndarray, lookback: int):
    checkpoints = sorted({w for w in [3, 10, 30, 60, 120, lookback] if w <= lookback})
    valid = (ages > 0) & (ages <= lookback)
    names = [f'exact_prior_match_within_{w}' for w in checkpoints]
    cols = [((ages>0)&(ages<=w)).astype(np.float32)[:,None] for w in checkpoints]
    cols += [np.where(valid, ages, 0).astype(np.float32)[:,None]]
    names += ['exact_previous_snapshot_age_steps_or_zero']
    return np.hstack(cols), names, checkpoints


def split_timeline(n: int, purge: int):
    a,b=int(.70*n),int(.85*n)
    train=np.arange(0,a-purge, dtype=np.int32)
    val=np.arange(a+purge,b-purge,dtype=np.int32)
    test=np.arange(b+purge,n,dtype=np.int32)
    if min(len(train),len(val),len(test)) <= 25:
        raise ValueError('Too few rows after chronological split and purge')
    return train,val,test


def threshold_for_normal_validation(p:np.ndarray, target_fpr:float)->float:
    if not len(p):
        raise ValueError('Normal validation rows are required')
    return float(np.nextafter(np.quantile(p, 1-target_fpr), np.inf))


def train_only_impute(x: np.ndarray, train: np.ndarray):
    if np.isfinite(x).all():
        return x
    x=x.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(x[train]),x[train],np.nan),axis=0)
    med=np.where(np.isfinite(med),med,0).astype(np.float32)
    ri,ci=np.where(~np.isfinite(x));x[ri,ci]=med[ci]
    return x


def metrics(name: str, kind: str, y: np.ndarray, p:np.ndarray, threshold:float):
    predicted=(p >= threshold).astype(np.int8)
    tn,fp,fn,tp=[int(v) for v in confusion_matrix(y,predicted,labels=[0,1]).ravel()]
    both=len(np.unique(y))==2
    return {'configuration':name,'evaluation':kind,'n':len(y),
            'normal':int((y==0).sum()),'replay':int((y==1).sum()),
            'accuracy':float(accuracy_score(y,predicted)),
            'balanced_accuracy':float(balanced_accuracy_score(y,predicted)) if both else np.nan,
            'roc_auc':float(roc_auc_score(y,p)) if both else np.nan,
            'average_precision':float(average_precision_score(y,p)) if both else np.nan,
            'recall':float(recall_score(y,predicted,zero_division=0)),
            'precision':float(precision_score(y,predicted,zero_division=0)),
            'fpr':float(fp/max(tn+fp,1)),
            'tn':tn,'fp':fp,'fn':fn,'tp':tp,'threshold':float(threshold)}


def make_graphs(out: Path, comp:pd.DataFrame, curve:pd.DataFrame, pc:pd.DataFrame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=comp[comp.evaluation=='all_test']
    chart_dir=out/'charts';chart_dir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,4.8))
    ax.barh(c.configuration, 100*c.roc_auc, color='0.35')
    ax.axvline(50,color='black',ls='--',lw=1,label='Chance ROC-AUC')
    ax.set_xlim(0,100);ax.set_xlabel('ROC-AUC (%)');ax.set_title('Normal vs. replay: model comparison')
    ax.legend();fig.tight_layout();fig.savefig(chart_dir/'01_roc_auc.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8))
    ax.barh(c.configuration,100*c.recall,color='0.35')
    ax.set_xlim(0,100);ax.set_xlabel('Replay detection rate (%)')
    ax.set_title('Replay recall at validation-calibrated 5% FPR target (rule is uncalibrated)')
    fig.tight_layout();fig.savefig(chart_dir/'02_replay_recall.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6))
    ax.plot(curve.lookback_steps,curve.test_replay_recall*100,marker='o',color='black',label='Replay recall')
    ax.plot(curve.lookback_steps,curve.test_normal_fpr*100,marker='s',ls='--',color='0.55',label='Normal false alarms')
    ax.set(xlabel='Maximum lookback (previous rows / minutes)',ylabel='Rate (%)',
           title='Exact historical-snapshot match: test set')
    ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(chart_dir/'03_detection_vs_lookback.png',dpi=160);plt.close(fig)
    groups=pc[pc.configuration.isin(['Baseline: four-step history','ML: history + 200-step context + exact match','Rule: exact-match lookup'])]
    if len(groups):
        p=groups.pivot(index='class_id',columns='configuration',values='recall')*100
        fig,ax=plt.subplots(figsize=(9,4.6))
        p.plot(kind='bar',ax=ax,color=['0.2','0.5','0.75'][:len(p.columns)])
        ax.set(xlabel='Replay label',ylabel='Recall (%)',title='Replay detection by attack class')
        ax.set_ylim(0,100);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(chart_dir/'04_replay_by_class.png',dpi=160);plt.close(fig)


def run(args):
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    print('IEEE14 LONG-HISTORY REPLAY BENCHMARK',flush=True)
    labels, x0, hist4, stamps, roots=read_ieee14(Path(args.data),args.max_rows)
    n=len(labels)
    if args.lookback < 4:
        raise ValueError('lookback must be >=4')
    print(f'Rows={n:,}; current channels=33; four-step raw=132; lookback={args.lookback}; '
          f'from={stamps.iloc[0]} to={stamps.iloc[-1]}',flush=True)
    delta_mins=stamps.diff().dt.total_seconds().dropna()/60
    frac_min=float(np.mean(delta_mins==1.0)) if len(delta_mins) else np.nan
    print(f'Consecutive one-minute timestamp fraction: {frac_min:.6f}',flush=True)
    if frac_min < .99:
        print('WARNING: A step is not always a minute; interpret window lengths as rows, not time.',flush=True)
    train_all,val_all,test_all=split_timeline(n,args.purge)
    eligible=np.isin(labels,(0,*REPLAY_IDS))
    y=np.isin(labels,REPLAY_IDS).astype(np.int8)
    tr=train_all[eligible[train_all]]
    va=val_all[eligible[val_all]]
    te=test_all[eligible[test_all]]
    for part,ii in [('train',tr),('validation',va),('test',te)]:
        print(f'{part}: normal={(labels[ii]==0).sum():,}; replay={(y[ii]==1).sum():,}',flush=True)
        if min((labels[ii]==0).sum(),(y[ii]==1).sum())<15:
            raise ValueError(f'Not enough normal/replay observations in {part}')
    if args.max_rows:
        print('SMOKE SUBSET: performance from a short prefix may not reflect the full dataset.',flush=True)

    print('Building causal exact-match ages from full observed timeline (NO labels)...',flush=True)
    ages=exact_prior_age(x0)
    exact,exact_names,checkpoints=exact_match_features(ages,args.lookback)
    print(f'Hist exact matches within {args.lookback} previous rows: '
          f'normal={( (ages[labels==0]>0)&(ages[labels==0]<=args.lookback) ).sum():,}; '
          f'replay={( (ages[y==1]>0)&(ages[y==1]<=args.lookback) ).sum():,}',flush=True)
    windows=sorted(set(int(x) for x in args.windows.split(',') if x.strip()))
    if not windows or any(w<1 or w>args.lookback for w in windows):
        raise ValueError('All --windows entries must be between 1 and --lookback')
    print('Building per-window causal long-term statistics...',flush=True)
    stats,stats_names=rolling_long_stats(x0,roots,windows)
    x0=None
    # Only currently labeled normal or replay rows are used in model fit/evaluation.
    configs=[('Baseline: four-step history',hist4),
             (f'ML: history + {args.lookback}-step context',np.hstack([hist4,stats]).astype(np.float32)),
             (f'ML: history + {args.lookback}-step exact match',np.hstack([hist4,exact]).astype(np.float32)),
             (f'ML: history + {args.lookback}-step context + exact match',
              np.hstack([hist4,stats,exact]).astype(np.float32))]
    del stats,hist4
    all_metrics=[];by_class=[];scores={'source_row':te,'timestamp':stamps.iloc[te].astype(str).to_numpy(),
                                      'label_multi':labels[te]}
    def evaluate_one(name,ptest,threshold):
        entry=metrics(name,'all_test',y[te],ptest,threshold);all_metrics.append(entry)
        print(f'  {name}: ROC-AUC={entry["roc_auc"]:.4f}, recall={entry["recall"]:.4f}, '
              f'FPR={entry["fpr"]:.5f}, TP={entry["tp"]:,}, FN={entry["fn"]:,}',flush=True)
        for lab in REPLAY_IDS:
            mask=labels[te]==lab
            if mask.any():
                by_class.append({'configuration':name,'class_id':lab,'n':int(mask.sum()),
                                 'recall':float(np.mean(ptest[mask]>=threshold))})
    print('Training Extra Trees (same splits/seed for all model variants)...',flush=True)
    for k,(name,arr) in enumerate(configs,1):
        print(f'[{k}/{len(configs)}] {name}: {arr.shape[1]} features',flush=True)
        arr=train_only_impute(arr,tr)
        clf=ExtraTreesClassifier(n_estimators=args.n_estimators, n_jobs=args.workers,
                                 class_weight='balanced',min_samples_leaf=2,
                                 max_features=0.75,random_state=args.seed)
        clf.fit(arr[tr],y[tr])
        pv=clf.predict_proba(arr[va])[:,1]
        threshold=threshold_for_normal_validation(pv[y[va]==0],args.target_fpr)
        pt=clf.predict_proba(arr[te])[:,1]
        evaluate_one(name,pt,threshold)
        scores[f'model_{k}_prob_replay']=pt.astype(np.float32)
        del clf,pv,pt,arr

    # A causal rule provides an interpretable benchmark and cannot learn labels.
    for horizon in checkpoints:
        pred=((ages[te]>0)&(ages[te]<=horizon)).astype(np.float64)
        name=f'Exact historical lookup <= {horizon} steps'
        if horizon==args.lookback:
            evaluate_one('Rule: exact-match lookup',pred,.5)
            scores['exact_lookback_rule']=pred.astype(np.int8)
    comp=pd.DataFrame(all_metrics);comp.to_csv(out/'model_comparison.csv',index=False)
    pc=pd.DataFrame(by_class);pc.to_csv(out/'replay_by_class.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'test_scores.csv',index=False)
    curve=[]
    for horizon in checkpoints:
        v=((ages[te]>0)&(ages[te]<=horizon))
        curve.append({'lookback_steps':horizon,'test_replay_n':int(y[te].sum()),
                      'test_normal_n':int((y[te]==0).sum()),
                      'test_replay_detected':int(v[y[te]==1].sum()),
                      'test_normal_fp':int(v[y[te]==0].sum()),
                      'test_replay_recall':float(v[y[te]==1].mean()),
                      'test_normal_fpr':float(v[y[te]==0].mean())})
    curve=pd.DataFrame(curve);curve.to_csv(out/'exact_match_by_lookback.csv',index=False)
    manifest={'dataset':str(args.data),'n':n,'lookback':args.lookback,'windows':windows,
              'chronological_split':'70/15/15 on whole timeline before normal/replay filtering',
              'purge_rows':args.purge,'allow_causal_unlabeled_history_before_test':True,
              'num_estimators':args.n_estimators,'seed':args.seed,'workers':args.workers,
              'target_fpr':args.target_fpr,'one_minute_timestamps_fraction':frac_min,
              'training_n':int(len(tr)),'validation_n':int(len(va)),'test_n':int(len(te)),
              'selected_classes':[0,*REPLAY_IDS],
              'note':'The 200-step lookback was investigated after examining this dataset: exploratory, not blind external validation.',
              'note2':'Uses exact float64 equality of 33 channels and previous observed snapshots (including other attack labels); no label information in features.',
              'note3':'Separate binary ExtraTrees replay benchmark, NOT original four-model CAPIN ensemble.',
              'note4':'Short-window baseline uses supplied t0-t3; prior matches and long stats use preceding complete-timeline rows only.'}
    (out/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2))
    make_graphs(out,comp,curve,pc)
    sm=['# IEEE14 longer-history replay detection results','',
        'This is a **separate normal-versus-replay Extra Trees experiment**, not unchanged CAPIN.','',
        f'Dataset rows: {n:,}; lookback {args.lookback} previous steps; one-minute interval: {frac_min:.2%}.','',
        '| Configuration | ROC-AUC | Replay recall | Normal FPR | TP | FN |',
        '|---|---:|---:|---:|---:|---:|']
    for r in all_metrics:
        sm.append(f'| {r["configuration"]} | {r["roc_auc"]:.3f} | {r["recall"]:.2%} | {r["fpr"]:.2%} | {r["tp"]:,} | {r["fn"]:,} |')
    sm+=['','## Notes',
          '- Exact lookup uses an online 200-step history and may detect copy/replay, but not all attacks.',
          '- The deterministic exact-match rule is not threshold-calibrated; its FPR arises from matching normal rows.',
          '- ML thresholds are selected using only normal validation scores at the requested FPR.',
          '- Windows are built without future samples or class labels, including at test time.',
          '- This test reuses a dataset whose replay ages were already inspected: report as exploratory.',
          '- Full CAPIN requires a separate adaptation of this longer-history feature module.']
    (out/'RESULTS_SUMMARY.md').write_text('\n'.join(sm)+'\n')
    print('\nWrote results to',out.resolve(),flush=True)


def self_test():
    x=np.array([[0.,0.],[1.,1.],[2.,2.],[1.,1.],[1.,1.],[0.,0.]],dtype=np.float64)
    ages=exact_prior_age(x)
    assert ages.tolist()==[-1,-1,-1,2,1,5],ages
    feat,names,c=exact_match_features(ages,5)
    assert feat[3,names.index('exact_prior_match_within_3')]==1
    assert feat[5,names.index('exact_prior_match_within_3')]==0
    assert feat[5,names.index('exact_prior_match_within_5')]==1
    xx=np.zeros((8,33),dtype=np.float64)
    xx[:,0]=np.arange(8)
    xx[:,20:]=2*np.arange(8)[:,None]
    roots=[f'Flow_{i}_{i+1}' for i in range(20)]+[f'Inj_{i}' for i in range(13)]
    long,nm=rolling_long_stats(xx,roots,[2,4])
    col=nm.index('Flow_0_1_deviation_from_prior_mean_2')
    assert np.isclose(long[4,col],1.5),long[4,col] # 4 - mean(2,3)
    assert np.isclose(long[0,col],0)
    tr,va,te=split_timeline(300,3)
    assert tr[-1]<va[0]<va[-1]<te[0]
    print('SELF-TEST PASSED: causal matching, windowed summaries, split, history flags')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data_external/IEEE14/IEEE14.csv')
    p.add_argument('--out-dir',default='results/ieee14_long_history_replay')
    p.add_argument('--lookback',type=int,default=200)
    p.add_argument('--windows',default='10,30,60,120,200',
                   help='Comma-separated causal rolling means; each <= lookback')
    p.add_argument('--purge',type=int,default=3,
                   help='Gap in excluded rows at timeline split boundaries; past-only rolling state is allowed')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--n-estimators',type=int,default=60)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--target-fpr',type=float,default=.05)
    p.add_argument('--max-rows',type=int,default=0)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test()
    else:
        if not 0<args.target_fpr<1:
            p.error('--target-fpr must be between 0 and 1')
        run(args)
