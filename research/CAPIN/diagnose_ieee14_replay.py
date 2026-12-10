#!/usr/bin/env python3
"""IEEE14 replay diagnostics: stream t=0, t=1 flows/injections; avoid full-data load.

Class 0=normal, replay labels 5/10/15/20/25/30. Uses same *candidate*
signed bus-balance residual as the CAPIN adapter; it is NOT validated AC physics.
Outputs descriptive distributions only; no training or attack classifier.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

FLOW=re.compile(r'^Flow_(\d+)_(\d+)_t-([01])$')
INJ=re.compile(r'^Inj_(\d+)_t-([01])$')
REPLAY={5,10,15,20,25,30}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out_dir',default='results/ieee14_replay_diagnostics')
    p.add_argument('--chunksize',type=int,default=25000)
    args=p.parse_args()
    cols=pd.read_csv(args.data,nrows=0).columns.tolist()
    flow0=sorted((c for c in cols if FLOW.fullmatch(c) and c.endswith('t-0')))
    inj0=sorted((c for c in cols if INJ.fullmatch(c) and c.endswith('t-0')))
    if len(flow0)!=20 or len(inj0)!=13:
        raise ValueError(f'Expected 20 flows and 13 injections at t-0; found {len(flow0)} flows, {len(inj0)} injections')
    flow1=[c.replace('t-0','t-1') for c in flow0]
    inj1=[c.replace('t-0','t-1') for c in inj0]
    needed=['Timestamp','label_multi']+flow0+inj0+flow1+inj1
    if any(c not in cols for c in needed): raise ValueError('Missing time-lagged measurement fields')
    bus_ids=[int(INJ.fullmatch(c).group(1)) for c in inj0]
    bus_ix={b:k for k,b in enumerate(bus_ids)}
    incid=np.zeros((len(bus_ids),len(flow0)),dtype='float32')
    for j,c in enumerate(flow0):
        a,b,t=map(int,FLOW.fullmatch(c).groups())
        if a in bus_ix: incid[bus_ix[a],j]+=1
        if b in bus_ix: incid[bus_ix[b],j]-=1
    data_by_label={}
    histories={'normal_total':0,'normal_previous_attack':0,'normal_prior3_attack':0}
    lag_exact=[0,0]; lag_count=0; last3=np.zeros(3,dtype=int)
    last_ts=None; unorder=0
    dtype={c:'float32' for c in flow0+inj0+flow1+inj1}
    total=0
    for chunk in pd.read_csv(args.data,usecols=needed,dtype=dtype,chunksize=args.chunksize):
        l=chunk.label_multi.to_numpy(dtype=int)
        timestamps=pd.to_datetime(chunk.Timestamp,dayfirst=True,errors='raise')
        if last_ts is not None and timestamps.iloc[0]<last_ts:unorder+=1
        unorder+=int((timestamps.diff().dropna()<pd.Timedelta(0)).sum())
        last_ts=timestamps.iloc[-1]
        n=len(chunk);total+=n
        f0=chunk[flow0].to_numpy(dtype='float32',copy=False)
        i0=chunk[inj0].to_numpy(dtype='float32',copy=False)
        f1=chunk[flow1].to_numpy(dtype='float32',copy=False)
        i1=chunk[inj1].to_numpy(dtype='float32',copy=False)
        r0=i0-f0@incid.T
        r1=i1-f1@incid.T
        metrics=np.column_stack((np.mean(np.abs(r0),axis=1),
                                 np.mean(np.abs(r1),axis=1),
                                 np.mean(np.abs(f0-f1),axis=1),
                                 np.mean(np.abs(i0-i1),axis=1))).astype('float32')
        for k in np.unique(l):
            group=data_by_label.setdefault(int(k),[])
            group.append(metrics[l==k])
        ext=np.concatenate((last3,l))
        prior1=ext[2:2+n]
        prior3=(prior1!=0)|(ext[1:1+n]!=0)|(ext[0:n]!=0)
        normal=l==0
        histories['normal_total']+=int(np.sum(normal))
        histories['normal_previous_attack']+=int(np.sum(normal&(prior1!=0)))
        histories['normal_prior3_attack']+=int(np.sum(normal&prior3))
        # Check measured history against the preceding row for one flow and injection
        meas=[f0[:,0],i0[:,0]];hist=[f1[:,0],i1[:,0]]
        for k in range(2):
            # Exclude cross-chunk boundary from this exactness check.
            lag_exact[k]+=int(np.sum(np.isclose(hist[k][1:],meas[k][:-1],rtol=1e-5,atol=1e-5)))
        lag_count+=max(n-1,0)
        last3=ext[-3:]
    fields=['balance_t0','balance_t1','flow_change_0_vs_1','injection_change_0_vs_1']
    bylabel={k:np.vstack(v) for k,v in data_by_label.items()}
    all_normal=bylabel.get(0)
    if all_normal is None:raise ValueError('No normal rows found')
    thresholds=np.quantile(all_normal,0.95,axis=0)
    rows=[]
    for group,ids in [('normal',[0]),('replay',sorted(REPLAY)),('other_attacks',[k for k in bylabel if k!=0 and k not in REPLAY])]:
        use=[bylabel[k] for k in ids if k in bylabel]
        if not use:continue
        block=np.vstack(use)
        row={'group':group,'n':len(block)}
        for j,field in enumerate(fields):
            a=block[:,j];ok=a[np.isfinite(a)]
            row[f'{field}_median']=float(np.median(ok)) if len(ok) else np.nan
            row[f'{field}_p95']=float(np.quantile(ok,.95)) if len(ok) else np.nan
            row[f'{field}_above_normal_p95']=float(np.mean(ok>thresholds[j])) if len(ok) else np.nan
        rows.append(row)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'replay_diagnostic_groups.csv',index=False)
    per=[]
    for k,block in sorted(bylabel.items()):
        per.append(dict(label=k,n=len(block),behavior='normal' if k==0 else 'replay' if k in REPLAY else 'other',
                        balance_t0_median=float(np.median(block[:,0])),
                        balance_t0_p95=float(np.quantile(block[:,0],.95)),
                        balance_t0_above_normal_p95=float(np.mean(block[:,0]>thresholds[0])),
                        flow_change_median=float(np.median(block[:,2])),
                        inj_change_median=float(np.median(block[:,3]))))
    pd.DataFrame(per).to_csv(out/'replay_diagnostic_by_class.csv',index=False)
    print('\nRows:',f'{total:,}','| nonmonotonic timestamp steps:',unorder)
    print('Historical exact-match fractions (chunk-internal, sample flow and injection):', [round(n/max(lag_count,1),6) for n in lag_exact])
    print('Normal rows with a preceding attack:',histories['normal_previous_attack'],'/',histories['normal_total'])
    print('Normal rows with an attack in preceding 3 rows:',histories['normal_prior3_attack'],'/',histories['normal_total'])
    print('\nDESCRIPTIVE DIAGNOSTICS (not model performance):')
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print('\nSaved:',out/'replay_diagnostic_groups.csv','and',out/'replay_diagnostic_by_class.csv')
    print('NOTE: signed balance is a candidate flow/injection proxy, not verified AC power-flow physics.')

if __name__=='__main__':main()
