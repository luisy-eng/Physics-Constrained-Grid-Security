#!/usr/bin/env python3
"""IEEE-14 FDIA retraining: matched ExtraTrees ablations, temporal and candidate DC bus-balance features.

NOT a reproduction of CAPIN's full four-classifier ensemble. Does not assert exact
AC power-flow physics. Use only after checking official legend_label.txt, orientation
and units. Never uses the target or timestamp as a prediction feature.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, roc_auc_score, average_precision_score)

F_RE = re.compile(r'^Flow_(\d+)_(\d+)_t-(\d+)$')
I_RE = re.compile(r'^Inj_(\d+)_t-(\d+)$')


def parse_ids(spec):
    if not spec.strip():
        return []
    vals=set()
    for item in spec.split(','):
        item=item.strip()
        if '-' in item:
            a,b=map(int,item.split('-',1)); vals.update(range(a,b+1))
        else:
            vals.add(int(item))
    return sorted(vals)


def metadata_columns(cols):
    flow={}; inj={}
    for k,c in enumerate(cols):
        m=F_RE.fullmatch(c)
        if m:
            a,b,t=map(int,m.groups()); flow[(a,b,t)]=k
        m=I_RE.fullmatch(c)
        if m:
            a,t=map(int,m.groups()); inj[(a,t)]=k
    lags=sorted({k[2] for k in flow})
    buses=sorted({k[0] for k in inj})
    edges=sorted({(a,b) for a,b,_ in flow})
    if not flow or not inj or not lags:
        raise ValueError('Could not identify IEEE14 Flow_i_j_t-N and Inj_i_t-N columns')
    for lag in lags:
        if not all((a,b,lag) in flow for a,b in edges) or not all((bus,lag) in inj for bus in buses):
            raise ValueError('Missing time-lagged flow/injection columns')
    return flow,inj,lags,buses,edges


def engineer(X, cols):
    """Return temporal summaries and candidate signed incidence balance features."""
    flow,inj,lags,buses,edges=metadata_columns(cols)
    # t-0 is present measurement; t-1/2/3 are history. No phasors available.
    temp=[]; names=[]
    vals={}
    for t in lags:
        fi=np.array([flow[(a,b,t)] for a,b in edges])
        ii=np.array([inj[(bus,t)] for bus in buses])
        ft=X[:,fi]; it=X[:,ii]
        vals[t]=(ft,it)
        for prefix,a in [('flow',ft),('inj',it)]:
            for name,v in [('abs_mean',np.mean(np.abs(a),axis=1)),
                           ('abs_max',np.max(np.abs(a),axis=1)),
                           ('std',np.std(a,axis=1)),
                           ('signed_mean',np.mean(a,axis=1))]:
                temp.append(v.astype('float32')); names.append(f'{prefix}_{name}_t{t}')
    for t in lags[1:]:
        for kind,j in [('flow',0),('inj',1)]:
            delta=vals[0][j]-vals[t][j]
            for k in range(delta.shape[1]):
                temp.append(delta[:,k].astype('float32')); names.append(f'{kind}_delta_0_{t}_{k}')
            temp.append(np.mean(np.abs(delta),axis=1).astype('float32')); names.append(f'{kind}_absdelta_avg_0_{t}')
    # Candidate incidence-balance scores: assumes Flow_a_b means signed a->b.
    # These are DC/lossless proxies until units and sign convention are confirmed.
    inc=np.zeros((len(buses),len(edges)),dtype=np.float32)
    bus_idx={v:k for k,v in enumerate(buses)}
    for j,(a,b) in enumerate(edges):
        if a in bus_idx:inc[bus_idx[a],j]+=1.0
        if b in bus_idx:inc[bus_idx[b],j]-=1.0
    topo=[]; topnames=[]; residuals={}
    for t in lags:
        ft,it=vals[t]
        estimated=ft@inc.T
        residue=it-estimated
        incident=np.abs(ft)@np.abs(inc).T
        denom=np.abs(it)+incident+0.05  # prevent noise-amplification around zero
        rel=np.abs(residue)/denom
        residuals[t]=residue
        for k,bus in enumerate(buses):
            topo.append(residue[:,k].astype('float32')); topnames.append(f'bus_{bus}_signed_balance_t{t}')
            topo.append(rel[:,k].astype('float32')); topnames.append(f'bus_{bus}_relative_balance_t{t}')
        for n,v in [('abs_mean',np.mean(np.abs(residue),axis=1)),
                    ('abs_max',np.max(np.abs(residue),axis=1)),
                    ('rel_mean',np.mean(rel,axis=1)),
                    ('rel_max',np.max(rel,axis=1))]:
            topo.append(v.astype('float32'));topnames.append(f'balance_{n}_t{t}')
    for t in lags[1:]:
        d=residuals[0]-residuals[t]
        topo.append(np.mean(np.abs(d),axis=1).astype('float32')); topnames.append(f'balance_temporal_delta_t{t}')
    return np.column_stack(temp).astype('float32'), names, np.column_stack(topo).astype('float32'), topnames, residuals


def split_times(N, purge):
    endtrain=int(N*0.7); endval=int(N*0.85)
    a=np.arange(0,endtrain-purge,dtype=int)
    b=np.arange(endtrain+purge,endval-purge,dtype=int)
    c=np.arange(endval+purge,N,dtype=int)
    if min(len(a),len(b),len(c))<10: raise ValueError('Not enough rows for chronological split')
    return a,b,c


def threshold_choice(y,prob):
    best=0.5; score=-np.inf
    for th in np.linspace(0.1,0.9,81):
        pred=prob>=th
        tp=np.sum((pred==1)&(y==1)); fn=np.sum((pred==0)&(y==1))
        fp=np.sum((pred==1)&(y==0)); tn=np.sum((pred==0)&(y==0))
        rec=tp/max(tp+fn,1); tnr=tn/max(tn+fp,1); fpr=1-tnr
        f1=2*tp/max(2*tp+fp+fn,1)
        v=.5*f1+.5*(rec+tnr)/2-.15*fpr
        if v>score: score=v; best=float(th)
    return best


def metrics(model,y,prob,threshold,split):
    pred=prob>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(configuration=model,evaluation=split,samples=len(y),normal=int(np.sum(y==0)),
                attack=int(np.sum(y==1)),accuracy=round(accuracy_score(y,pred),5),
                balanced_accuracy=round(balanced_accuracy_score(y,pred),5) if len(np.unique(y))==2 else None,
                f1=round(f1_score(y,pred,zero_division=0),5),
                roc_auc=round(roc_auc_score(y,prob),5) if len(np.unique(y))==2 else None,
                pr_auc=round(average_precision_score(y,prob),5) if len(np.unique(y))==2 else None,
                fpr=round(fp/max(fp+tn,1),5),recall=round(tp/max(tp+fn,1),5),
                tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn),threshold=threshold)


def impute_matrix(X,tr_idx):
    # Separate training-only median imputation for each configuration.
    good=np.where(np.isfinite(X),X,np.nan)
    med=np.nanmedian(good[tr_idx],axis=0)
    med=np.where(np.isfinite(med),med,0).astype('float32')
    bad=~np.isfinite(X)
    if bad.any():
        X=X.copy()
        rows,cols=np.where(bad)
        X[rows,cols]=med[cols]
    return X


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data_external/IEEE14/IEEE14.csv')
    p.add_argument('--out_dir',default='results/ieee14_retrain')
    p.add_argument('--normal-label',type=int,default=0,help='Verify this against legend_label.txt FIRST')
    p.add_argument('--holdout-labels',default='21-30',help='Attack class IDs withheld entirely from training and validation; choose based on legend')
    p.add_argument('--max-rows',type=int,default=0,help='For smoke tests only: equally spaced subset in original chronological order')
    p.add_argument('--train-cap',type=int,default=0,help='Optional training subsample cap (0 means all eligible training rows)')
    p.add_argument('--n-estimators',type=int,default=60)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--purge',type=int,default=3)
    args=p.parse_args()
    rng=np.random.default_rng(args.seed)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    print('Reading IEEE14 dataset; this can use several hundred MB of RAM...',flush=True)
    df=pd.read_csv(args.data,low_memory=False)
    if not {'Timestamp','label_multi'}.issubset(df.columns): raise ValueError('Missing Timestamp or label_multi')
    meas=[c for c in df if F_RE.fullmatch(c) or I_RE.fullmatch(c)]
    flow,inj,lags,buses,edges=metadata_columns(meas)
    if len(meas)!=132: print(f'WARNING: expected 132 measurements; found {len(meas)}')
    dt=pd.to_datetime(df['Timestamp'],dayfirst=True,errors='coerce')
    if dt.isna().any(): raise ValueError(f'Invalid timestamps: {dt.isna().sum()} rows')
    order=np.argsort(dt.to_numpy(),kind='stable')
    df=df.iloc[order].reset_index(drop=True)
    dates=dt.iloc[order].reset_index(drop=True)
    if args.max_rows and args.max_rows<len(df):
        take=np.linspace(0,len(df)-1,args.max_rows,dtype=int)
        df=df.iloc[take].reset_index(drop=True)
        dates=dates.iloc[take].reset_index(drop=True)
    labels=pd.to_numeric(df['label_multi'],errors='raise').to_numpy(dtype=int)
    labels_count={str(k):int(v) for k,v in sorted(Counter(labels).items())}
    held=parse_ids(args.holdout_labels)
    if args.normal_label in held: raise ValueError('Normal label cannot be an unseen attack label')
    if args.normal_label not in labels: raise ValueError('Normal class not present')
    X=df[meas].to_numpy(dtype='float32',copy=True)
    N=len(df);print(f'Rows={N:,}, numerical features={len(meas)}, chronological timestamps={dates.iloc[0]} to {dates.iloc[-1]}',flush=True)
    print('Assumed normal label:',args.normal_label,'(VERIFY legend_label.txt)')
    print('Held-out attack class IDs:',held)
    tr,va,te=split_times(N,args.purge)
    tr=tr[~np.isin(labels[tr],held)]
    va=va[~np.isin(labels[va],held)]
    if args.train_cap and args.train_cap<len(tr):tr=np.sort(rng.choice(tr,size=args.train_cap,replace=False))
    if len(np.unique(labels[tr]==args.normal_label))<2 or len(np.unique(labels[va]==args.normal_label))<2:
        raise ValueError('Train/validation missing benign or attack class; check labels and split')
    y=(labels!=args.normal_label).astype(int)
    print(f'Train={len(tr):,} val={len(va):,} test={len(te):,}; test unknown attacks={int(np.sum(np.isin(labels[te],held))):,}',flush=True)
    # Check if histories truly overlap between consecutive timestamps. Diagnostic, not training feature.
    lag_check={}
    if args.max_rows==0:
        for c in [f'Flow_1_2_t-0',f'Inj_2_t-0']:
            older=c.replace('t-0','t-1')
            if c in meas and older in meas:
                u=X[1:,meas.index(older)];v=X[:-1,meas.index(c)]
                lag_check[c]=dict(fraction_exact=float(np.mean(np.isclose(u,v,atol=1e-5,rtol=1e-5))),
                                  median_abs_delta=float(np.median(np.abs(u-v))))
    del df
    print('Engineering temporal/physics features...',flush=True)
    T,tnames,P,pnames,resids=engineer(X,meas)
    configs=[('Raw ML',X),('Raw + CAPIN-style temporal',np.column_stack((X,T))),
             ('Raw + candidate bus balance',np.column_stack((X,P))),
             ('Raw + temporal + bus balance',np.column_stack((X,T,P)))]
    subset_masks=[('all_test',np.ones(len(te),dtype=bool)),
                  ('known_attack_types',~np.isin(labels[te],held)),
                  ('heldout_attack_types',np.isin(labels[te],held)|(labels[te]==args.normal_label))]
    results=[];rates=[]
    for name,Z in configs:
        print(f'\nTraining {name}: {Z.shape[1]} features...',flush=True)
        Z=impute_matrix(Z,tr)
        model=ExtraTreesClassifier(n_estimators=args.n_estimators,random_state=args.seed,
                                   class_weight='balanced',min_samples_leaf=2,
                                   max_features=0.75,n_jobs=args.workers)
        model.fit(Z[tr],y[tr])
        pv=model.predict_proba(Z[va])[:,1]
        th=threshold_choice(y[va],pv)
        pt=model.predict_proba(Z[te])[:,1]
        for subset,mask in subset_masks:
            yy=y[te][mask];pp=pt[mask]
            if len(yy)>0:
                m=metrics(name,yy,pp,th,subset);results.append(m)
                print(f' {subset}: ROC-AUC={m["roc_auc"]}, balanced={m["balanced_accuracy"]}, FPR={m["fpr"]}, recall={m["recall"]}',flush=True)
        for k in sorted(np.unique(labels[te])):
            idx=labels[te]==k
            rates.append(dict(configuration=name,class_id=int(k),n=int(np.sum(idx)),
                              observed_label='normal' if k==args.normal_label else 'attack',
                              attack_alarm_rate=float(np.mean(pt[idx]>=th)),
                              seen_in_training=bool(k in labels[tr])))
        del Z,model
    pd.DataFrame(results).to_csv(out/'model_comparison.csv',index=False)
    pd.DataFrame(rates).to_csv(out/'per_attack_class_rates.csv',index=False)
    d=[]
    for t,res in resids.items():
        score=np.mean(np.abs(res),axis=1)
        for desc,indexes in [('train_normal',tr[y[tr]==0]),('test_normal',te[y[te]==0]),('test_attack',te[y[te]==1])]:
            s=score[indexes]
            if len(s):d.append(dict(lag=t,group=desc,n=len(s),median_abs_balance=float(np.median(s)),
                                   p95_abs_balance=float(np.quantile(s,0.95))))
    pd.DataFrame(d).to_csv(out/'bus_balance_diagnostics.csv',index=False)
    manifest=dict(dataset=str(args.data),rows=N,features=len(meas),time_min=str(dates.iloc[0]),time_max=str(dates.iloc[-1]),
                  duplicate_timestamps=int(dates.duplicated().sum()),labels=labels_count,
                  normal_label_assumed=args.normal_label,heldout_labels=held,
                  train_rows=len(tr),validation_rows=len(va),test_rows=len(te),
                  lag_history_adjacency=lag_check,seed=args.seed,purge=args.purge,n_estimators=args.n_estimators,
                  note='CAPIN-inspired matched ExtraTrees ablation, NOT faithful CAPIN ensemble. Flow sign/unit assumptions unverified. Balance is DC/lossless candidate, not true AC KCL.')
    (out/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('\nSAVED to',out,flush=True)

if __name__=='__main__':cli()
