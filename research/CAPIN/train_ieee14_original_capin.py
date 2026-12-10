#!/usr/bin/env python3
"""Retrain the user's ORIGINAL CAPIN core on IEEE14 with a narrow external adapter.

The original capinn.py is dynamically imported unchanged. Its CapinModel is used
for all XGBoost/RandomForest/ExtraTrees/MLP training, weighting, ensemble fitting
and threshold selection. IEEE14's Flow/Inj columns cannot be interpreted as the
original relay voltage/current channels, so the *input feature adapter* differs.

Modes:
  --physics-mode ieee14  : CAPIN core + transparent IEEE14 power-flow proxies
  --physics-mode none    : same original CAPIN core on raw IEEE14 measurements
  --physics-mode original-relay: run the EXACT original MSU relay feature
                                extractor; it produces 0 physics/constraint
                                columns on IEEE14 because sensor names differ
  --normalization as-written : completely unchanged CapinModel feature building
  --normalization train-only: ONE narrowly scoped feature-normalization repair,
                              leaving the entire fitting/ensemble logic unchanged

Neither configuration claims exact original CAPIN physics features on new data.
IEEE14 bus balance assumes directed power flows and a lossless approximation:
measurement orientation, units and system model need external verification.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

FLOW_RE = re.compile(r"^Flow_(\d+)_(\d+)_t-(\d+)$")
INJ_RE = re.compile(r"^Inj_(\d+)_t-(\d+)$")


def load_original(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Original CAPIN not found: {path}. Expected your existing capinn.py")
    spec = importlib.util.spec_from_file_location("capin_original_unmodified", path.resolve())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not all(hasattr(module, s) for s in ("CapinModel", "PreparedData", "normalize_frame", "stratified_split")):
        raise RuntimeError("This does not appear to be the original CAPIN file used in our experiments.")
    if not getattr(module, "HAS_XGB", False):
        raise RuntimeError("Install xgboost in your .venv before testing full CAPIN: pip install xgboost")
    return module


def class_ids(text):
    result = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a,b = map(int, token.split("-",1))
            if a > b: raise ValueError("Invalid holdout range")
            result.update(range(a,b+1))
        else:
            result.add(int(token))
    return sorted(result)


def metadata(cols):
    flow = {}; inj = {}
    for col in cols:
        f = FLOW_RE.fullmatch(col)
        g = INJ_RE.fullmatch(col)
        if f:
            a,b,t = map(int, f.groups()); flow[a,b,t] = col
        if g:
            a,t = map(int, g.groups()); inj[a,t] = col
    lags = sorted({k[2] for k in flow})
    edges = sorted({(a,b) for a,b,t in flow if t == 0})
    buses = sorted({a for a,t in inj if t == 0})
    if not edges or not buses or lags != [0,1,2,3]:
        raise ValueError("Expected IEEE14 flow/injection channels at t-0, t-1, t-2, t-3")
    for t in lags:
        for a,b in edges:
            if (a,b,t) not in flow: raise ValueError(f"Missing Flow_{a}_{b}_t-{t}")
        for b in buses:
            if (b,t) not in inj: raise ValueError(f"Missing Inj_{b}_t-{t}")
    return flow,inj,edges,buses


def ieee14_features(raw: pd.DataFrame):
    """Build bounded, transparent dataset-specific analogues of CAPIN features.

    Does NOT rename power flows to voltages/currents or use fictitious impedances.
    All outputs use only features from the *same example* (including its stored lags).
    """
    flow, inj, edges, buses = metadata(raw.columns)
    F = np.stack([raw[flow[a,b,0]].to_numpy(dtype=np.float32,copy=False) for a,b in edges],axis=1)
    J = np.stack([raw[inj[b,0]].to_numpy(dtype=np.float32,copy=False) for b in buses],axis=1)
    F1 = np.stack([raw[flow[a,b,1]].to_numpy(dtype=np.float32,copy=False) for a,b in edges],axis=1)
    J1 = np.stack([raw[inj[b,1]].to_numpy(dtype=np.float32,copy=False) for b in buses],axis=1)
    dF = F-F1; dJ = J-J1

    phys = {}
    phys["flow_mean"] = F.mean(axis=1)
    phys["flow_std"] = F.std(axis=1)
    phys["flow_abs_mean"] = np.abs(F).mean(axis=1)
    phys["flow_abs_max"] = np.abs(F).max(axis=1)
    phys["injection_mean"] = J.mean(axis=1)
    phys["injection_std"] = J.std(axis=1)
    phys["injection_abs_mean"] = np.abs(J).mean(axis=1)
    phys["injection_abs_max"] = np.abs(J).max(axis=1)
    for k,(a,b) in enumerate(edges):
        phys[f"flow_{a}_{b}_change_01"] = dF[:,k]
    for k,b in enumerate(buses):
        phys[f"inj_{b}_change_01"] = dJ[:,k]
    phys["flow_change_mean_abs"] = np.abs(dF).mean(axis=1)
    phys["flow_change_max_abs"] = np.abs(dF).max(axis=1)
    phys["injection_change_mean_abs"] = np.abs(dJ).mean(axis=1)
    phys["injection_change_max_abs"] = np.abs(dJ).max(axis=1)

    # Directed incidence only at measured nodes; missing Inj_1 is never fabricated.
    B = np.zeros((len(buses),len(edges)),dtype=np.float32)
    bus_to_row = {b:k for k,b in enumerate(buses)}
    for k,(a,b) in enumerate(edges):
        if a in bus_to_row: B[bus_to_row[a],k] += 1.0
        if b in bus_to_row: B[bus_to_row[b],k] -= 1.0
    balance = J - F @ B.T  # lossy real AC power-flow may violate this naturally
    total_flow = np.abs(F) @ np.abs(B).T
    relative = np.abs(balance) / (np.abs(J)+total_flow+0.05)
    for k,b in enumerate(buses):
        phys[f"bus_{b}_candidate_signed_balance"] = balance[:,k]
        phys[f"bus_{b}_candidate_relative_balance"] = relative[:,k]
    phys["candidate_balance_mean_abs"] = np.abs(balance).mean(axis=1)
    phys["candidate_balance_max_abs"] = np.abs(balance).max(axis=1)
    phys["candidate_balance_mean_rel"] = relative.mean(axis=1)
    phys["candidate_balance_max_rel"] = relative.max(axis=1)

    # Only four available, meaningful candidate scores. Unlike the original
    # dataset we do not have relay protection, frequency, phasors, or impedance.
    constr = {
      "candidate_power_balance_mean": np.abs(balance).mean(axis=1),
      "candidate_power_balance_max": np.abs(balance).max(axis=1),
      "flow_temporal_change": np.abs(dF).mean(axis=1),
      "injection_temporal_change": np.abs(dJ).mean(axis=1),
    }
    xp = pd.DataFrame(phys, index=raw.index).astype(np.float32)
    xc = pd.DataFrame(constr, index=raw.index).astype(np.float32)
    return xp,xc


def load_ieee14(path, max_rows):
    if not path.is_file(): raise FileNotFoundError(path)
    # Float32 avoids a float64 duplicate of the 500k x 132 measurement array.
    header = pd.read_csv(path,nrows=0).columns.tolist()
    cols = [c for c in header if FLOW_RE.fullmatch(c) or INJ_RE.fullmatch(c)]
    if "Timestamp" not in header or "label_multi" not in header:
        raise ValueError("IEEE14.csv must contain Timestamp and label_multi")
    metadata(cols)
    dtypes = {c:"float32" for c in cols}; dtypes["label_multi"] = "int16"
    df = pd.read_csv(path, usecols=["Timestamp","label_multi",*cols],dtype=dtypes)
    dates = pd.to_datetime(df["Timestamp"],format="%d/%m/%Y %H:%M",errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Invalid timestamps in {dates.isna().sum()} rows")
    order = np.argsort(dates.to_numpy(),kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    dates = dates.iloc[order].reset_index(drop=True)
    if max_rows and max_rows<len(df):
        sample_idx = np.linspace(0,len(df)-1,max_rows).astype(int)
        df = df.iloc[sample_idx].reset_index(drop=True)
        dates = dates.iloc[sample_idx].reset_index(drop=True)
    labels = df["label_multi"].to_numpy(dtype=np.int16)
    raw = df[cols].reset_index(drop=True)
    return raw,labels,dates


def split_indices(labels, original, split, seed, purge, held, remove_history=True):
    n = len(labels); y=(labels!=0).astype(np.int8)
    if split == "random":
        tr,va,te=original.stratified_split(y,seed)
    else:
        e1,e2=int(n*0.70),int(n*0.85)
        tr=np.arange(0,e1-purge,dtype=np.int32)
        va=np.arange(e1+purge,e2-purge,dtype=np.int32)
        te=np.arange(e2+purge,n,dtype=np.int32)
    if held:
        banned=np.isin(labels,held)
        if remove_history:
            # Historical fields contain measurements t-1/t-2/t-3. Exclude
            # current training/validation rows whose history contains heldout.
            history_banned=banned.copy()
            for lag in (1,2,3):
                history_banned[lag:] |= banned[:-lag]
            banned=history_banned
        tr=tr[~banned[tr]]; va=va[~banned[va]]
    if min(len(tr),len(va),len(te))<10: raise ValueError("Not enough examples in one partition")
    for nm,ix in [("train",tr),("validation",va),("test",te)]:
        if len(np.unique(y[ix]))<2:
            raise ValueError(f"{nm} partition contains only one class")
    return tr,va,te


def calculate_metrics(configuration,evaluation,y,prob,threshold):
    pred=(prob>=threshold).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(configuration=configuration,evaluation=evaluation,samples=len(y),
        normal=int((y==0).sum()),attack=int((y==1).sum()),
        accuracy=float(accuracy_score(y,pred)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),
        roc_auc=float(roc_auc_score(y,prob)),
        pr_auc=float(average_precision_score(y,prob)),
        fpr=float(fp/max(1,fp+tn)),fnr=float(fn/max(1,fn+tp)),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),threshold=float(threshold))


def train_only_normalization(original):
    class TrainOnlyCapin(original.CapinModel):
        """Sole code-path difference: fit constraint percentiles on TRAIN ONLY."""
        def fit(self,prepared,train_idx,val_idx):
            self._constraint_norm=original.normalize_frame(prepared.constraints,fit_index=train_idx).astype(np.float32)
            super().fit(prepared,train_idx,val_idx)
        def _build_feature_matrix(self,prepared,indices):
            parts=[prepared.x_raw]
            if self.use_physics: parts.append(prepared.x_physics)
            if self.use_constraints:
                parts.append(self._constraint_norm.add_prefix("constraint_"))
            return pd.concat(parts,axis=1).iloc[indices]
    return TrainOnlyCapin


def self_test():
    # Known-answer signed conservation on 3-node, two-edge toy network:
    # Edge 1->2 2 units; edge 2->3 3 units. Net injections at buses 2,3 are +1,-3.
    cols=[]
    for t in range(4):
        cols += [f"Flow_1_2_t-{t}",f"Flow_2_3_t-{t}",f"Inj_2_t-{t}",f"Inj_3_t-{t}"]
    x = np.tile(np.array([2.,3.,1.,-3.],dtype=np.float32),4)
    df=pd.DataFrame(np.tile(x,(8,1)),columns=cols)
    feat,cons=ieee14_features(df)
    assert np.allclose(feat["candidate_balance_mean_abs"],0,atol=1e-7)
    df.loc[0,"Inj_2_t-0"]=2.
    feat,cons=ieee14_features(df)
    assert np.isclose(feat.loc[0,"candidate_balance_mean_abs"],.5)
    assert np.isclose(feat.loc[1,"candidate_balance_mean_abs"],0.)
    assert len(cons.columns)==4
    print("SELF-TEST PASSED: incidence signs, injection balance, isolation and constraint outputs")


def run(args):
    t0=time.time()
    original=load_original(Path(args.capin_module))
    if args.self_test:
        self_test(); return
    held=class_ids(args.holdout_labels)
    if args.normal_label!=0:
        raise ValueError("IEEE14 legend verifies normal class 0. Use --normal-label 0")
    if 0 in held: raise ValueError("Normal class cannot be withheld")
    print("ORIGINAL CAPIN module:",Path(args.capin_module).resolve(),flush=True)
    print("CAPIN core: unmodified CapinModel.fit(), 4 learners, original optimization",flush=True)
    print("Normalization:",args.normalization, " Physics adapter:",args.physics_mode,flush=True)
    print("Reading IEEE14 data...",flush=True)
    raw,labels,dates=load_ieee14(Path(args.data),args.max_rows)
    print(f"Rows={len(labels):,}; raw_features={raw.shape[1]}; dates={dates.min()} ... {dates.max()}",flush=True)
    tr,va,te=split_indices(labels,original,args.split,args.seed,args.purge,held,not args.allow_holdout_history)
    print(f"Split={args.split} train={len(tr):,}, validation={len(va):,}, test={len(te):,}",flush=True)
    y=(labels!=0).astype(np.int8)
    if held: print(f"Withheld categories={held}; test withheld samples={int(np.isin(labels[te],held).sum()):,}",flush=True)
    # Original implementation imputes on ALL data (leakage). Here the dataset
    # adapter fits median on training only; core model remains unmodified.
    imputer=SimpleImputer(strategy="median",keep_empty_features=True)
    imputer.fit(raw.iloc[tr])
    raw=pd.DataFrame(imputer.transform(raw).astype("float32",copy=False),columns=raw.columns)
    if args.physics_mode=="ieee14":
        xp,xc=ieee14_features(raw)
    elif args.physics_mode=="original-relay":
        xp,xc=original.build_physics_features(raw)
        if xp.empty and xc.empty:
            print("NOTE: original relay feature builder produces ZERO physics features on IEEE14; this is an architecture-only control.",flush=True)
    else:
        xp=pd.DataFrame(index=raw.index); xc=pd.DataFrame(index=raw.index)
    print(f"Adapted physics_features={xp.shape[1]}; candidate_constraint_scores={xc.shape[1]}",flush=True)
    prepared=original.PreparedData(x_raw=raw,x_physics=xp,constraints=xc,y=y,
                                    groups=np.zeros(len(y),dtype=int),feature_names=raw.columns.tolist())
    Model = original.CapinModel if args.normalization=="as-written" else train_only_normalization(original)
    model = Model(seed=args.seed,use_physics=args.physics_mode!="none",
                  use_constraints=args.physics_mode!="none",use_nn=True,use_ensemble=True)
    print("Training ORIGINAL CAPIN ensemble...",flush=True)
    model.fit(prepared,tr,va)
    print("Learners:",[type(m).__name__ for m in model.models],flush=True)
    print("Ensemble weights:",model.weights," threshold:",model.threshold,flush=True)
    prob=model.predict_proba(prepared,te)
    tests=[("all_test",np.ones(len(te),dtype=bool))]
    if held:
        tests.extend([("known_attack_types",~np.isin(labels[te],held)),
                      ("heldout_attack_types",np.isin(labels[te],held)|(labels[te]==0))])
    rows=[]
    for name,mask in tests:
        if not np.any(mask):continue
        if len(np.unique(y[te][mask]))<2:continue
        row=calculate_metrics(f"Original CAPIN core | {args.physics_mode} | {args.normalization}",
                              name,y[te][mask],prob[mask],model.threshold)
        rows.append(row)
        print(f" {name}: Acc={row['accuracy']:.5f}, ROC-AUC={row['roc_auc']:.5f}, recall={row['recall']:.5f}, FPR={row['fpr']:.5f}, FN={row['fn']}",flush=True)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"model_comparison.csv",index=False)
    pd.DataFrame([{"class_id":int(k),"samples":int((labels[te]==k).sum()),
                   "alarm_rate":float(np.mean(prob[labels[te]==k]>=model.threshold)),
                   "seen_in_training":bool(np.any(labels[tr]==k))}
                  for k in np.unique(labels[te])]).to_csv(out/"per_attack_class_rates.csv",index=False)
    fingerprint=hashlib.sha256(Path(args.capin_module).read_bytes()).hexdigest()
    manifest=dict(experiment="Original CAPIN core, IEEE14 dataset input adapter",
                  original_capin_file=str(Path(args.capin_module).resolve()),original_capin_sha256=fingerprint,
                  unchanged_core=(args.normalization=="as-written"),
                  normalization=args.normalization,physics_mode=args.physics_mode,
                  nrows=len(labels),raw_features=raw.shape[1],physics_features=xp.shape[1],
                  constraint_features=xc.shape[1],label_counts={str(k):int(v) for k,v in Counter(labels).items()},
                  holdout_labels=held,split=args.split,purge=args.purge,
                  removed_heldout_historical_windows=(not args.allow_holdout_history),
                  train_rows=len(tr),val_rows=len(va),test_rows=len(te),
                  train_dates=[str(dates.iloc[tr].min()),str(dates.iloc[tr].max())],
                  test_dates=[str(dates.iloc[te].min()),str(dates.iloc[te].max())],
                  learner_types=[type(m).__name__ for m in model.models],weights=model.weights.tolist(),
                  threshold=float(model.threshold),training_elapsed_seconds=time.time()-t0,
                  caution="IEEE14 feature/constraint adapter differs from original MSU relay feature engineering. The bus-balance proxy assumes lossless directed flows and unverified signs/units. Original as-written CAPIN uses full-sample constraint percentile normalization; train-only mode corrects that at feature preprocessing boundary. Observations with withheld labels can still indirectly influence some nearby lagged test examples; labels only designate the current timestep.")
    (out/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2))
    if args.save_model:
        import joblib
        # Models are standard XGB/sklearn objects, not a custom CAPIN pickle.
        # The adapter script and original CAPIN file remain necessary for new inference.
        bundle={"learners": model.models,
                "ensemble_weights": np.asarray(model.weights,dtype=float),
                "decision_threshold":float(model.threshold),
                "raw_columns":raw.columns.tolist(),
                "physics_columns":xp.columns.tolist(),
                "constraint_columns":xc.columns.tolist(),
                "training_imputer":imputer,
                "capin_source_sha256":fingerprint,
                "physics_mode":args.physics_mode,
                "normalization":args.normalization}
        joblib.dump(bundle,out/"capin_ieee14_trained_models.joblib",compress=3)
        print("Saved model bundle:",out/"capin_ieee14_trained_models.joblib",flush=True)
    print("Saved:",out,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data",default="./data_external/IEEE14/IEEE14.csv")
    ap.add_argument("--capin-module",default="./capinn.py",help="Your ORIGINAL unchanged CAPIN source file")
    ap.add_argument("--out_dir",default="./results/ieee14_original_capin")
    ap.add_argument("--normal-label",type=int,default=0)
    ap.add_argument("--physics-mode",choices=["ieee14","none","original-relay"],default="ieee14")
    ap.add_argument("--normalization",choices=["as-written","train-only"],default="as-written")
    ap.add_argument("--split",choices=["chronological","random"],default="chronological")
    ap.add_argument("--holdout-labels",default="",help="e.g. 21-30 or 5,10,15,20,25,30")
    ap.add_argument("--allow-holdout-history",action="store_true",help="Do not exclude train/val rows whose prior 3 steps contain heldout labels")
    ap.add_argument("--max-rows",type=int,default=0,help="Evenly spaced smoke subset of rows, 0=all")
    ap.add_argument("--purge",type=int,default=3,help="Rows excluded either side of chronological split boundaries")
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--save-model",action="store_true",help="Also save all four trained learners, imputer, ensemble weights and schema (can be large)")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    run(args)

if __name__ == "__main__": main()
