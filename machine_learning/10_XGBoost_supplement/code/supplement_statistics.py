"""Participant-paired analyses of archived OOF predictions and the prespecified refit."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'program'))
from revision_design import (CLIN,C,QC,FULL,HBA,HBF,HBC,COMPACT,OVERALL,COOK_ID,guided,
                             read_json,foldname,root_data)
from revision_statistics import stratified
from statistics_rf import metrics,holm,resample
from scipy.stats import norm
import numpy as np
import pandas as pd
import json
P=ROOT/'06_statistics'
OUT=HERE.parent/'statistics'
OUT.mkdir(exist_ok=True)
def write(df,name):df.to_csv(OUT/name,index=False,float_format='%.17g')
def read(name):return pd.read_csv(P/name,float_precision='round_trip')
def paired(a,b,y,d):
    ma=metrics(y,a);mb=metrics(y,b)
    sa=resample(a,y,d);sb=resample(b,y,d)
    pos,neg=d[:2]
    def wins(p):return (p[pos,None]>p[None,neg]).astype(float)+.5*(p[pos,None]==p[None,neg])
    w=wins(a)-wins(b)
    se=np.sqrt(np.var(w.mean(axis=1),ddof=1)/len(pos)+np.var(w.mean(axis=0),ddof=1)/len(neg))
    delta=ma['auc']-mb['auc']
    raw=2*norm.sf(abs(delta)/se) if se else float(abs(delta)<1e-14)
    lo,hi=np.quantile(sa['auc']-sb['auc'],[.025,.975])
    bl,bh=np.quantile(sa['brier']-sb['brier'],[.025,.975])
    return dict(n=len(y),model_auc=ma['auc'],reference_auc=mb['auc'],delta_auc=delta,ci_low=lo,ci_high=hi,
                DeLong_SE=se,raw_p=raw,delta_brier=ma['brier']-mb['brier'],delta_brier_low=bl,delta_brier_high=bh,
                bootstrap_n=5000,bootstrap_seed=20261128)
def weights(y,draw):
    w=np.zeros((len(draw[4]),len(y)))
    w[:,draw[0]]=draw[4];w[:,draw[1]]=draw[5]
    return w
def roc_intervals(p,y,w):
    order=np.argsort(-p,kind='stable')
    ends=np.r_[np.diff(p[order])!=0,True]
    yy=y[order];sw=w[:,order]
    tp=np.cumsum(sw*yy,axis=1)[:,ends]/yy.sum()
    fp=np.cumsum(sw*(1-yy),axis=1)[:,ends]/(len(y)-yy.sum())
    grid=np.linspace(0,1,101)
    curves=np.array([np.interp(grid,np.r_[0,fx],np.r_[0,tx]) for fx,tx in zip(fp,tp)])
    return pd.DataFrame(dict(fpr=grid,tpr_low=np.percentile(curves,2.5,axis=0),tpr_high=np.percentile(curves,97.5,axis=0)))
def original_stats():
    data,_=root_data(ROOT)
    ids=read_json(ROOT/'01_protocol/splits.json')['participant_ids']
    frame=data.set_index('Patient_ID').loc[ids];y=frame.outcome.to_numpy(int)
    v=read('oof_mean.csv.gz').query("objective=='auc'").pivot(index='patient_id',columns=['algorithm','strategy'],values='p').loc[ids]
    detailed=read('oof_detail.csv.gz').query("objective=='auc' and algorithm=='XGB'")
    source=read('master.csv').query("algorithm=='XGB' and objective=='auc'").set_index('strategy')
    reps=read('repetitions.csv').query("objective=='auc'").set_index(['algorithm','strategy','repetition']).auc
    d=stratified(y)
    with np.load(P/'paired_bootstrap.npz') as ref:
        assert np.array_equal(ids,ref['participant_ids'])
        assert np.array_equal(d[2],ref['pos_idx']) and np.array_equal(d[3],ref['neg_idx'])
        assert np.max(np.abs(resample(v['XGB',FULL].to_numpy(),y,d)['auc']-ref['__'.join(('XGB',FULL,'auc'))]))<1e-12
    cross=[('RF',COMPACT,'LR',C),('RF',OVERALL,'LR',C),('XGB',FULL,'LR',C)]
    rows=[];repeat=[]
    for fam,items in [('Cross-algorithm vs Clinical LR',cross),('Independent vs RF-guided (descriptive)',[('XGB',FULL,'XGB',guided(FULL))])]:
        local=[]
        for a,s,b,t in items:
            tag=dict(family=fam,algorithm=a,model=s,reference_algorithm=b,reference=t)
            z=paired(v[a,s].to_numpy(),v[b,t].to_numpy(),y,d)
            dd=reps.loc[a,s]-reps.loc[b,t]
            local.append(dict(**tag,**z,better=int((dd>1e-12).sum()),tied=int((abs(dd)<=1e-12).sum()),worse=int((dd< -1e-12).sum())))
            repeat.extend(dict(**tag,repetition=k,delta_auc=val) for k,val in dd.items())
        if fam.startswith('Cross'):
            for row,adjusted in zip(local,holm([r['raw_p'] for r in local])):row.update(holm_p=adjusted,family_size=3)
        else:local[0].update(holm_p=np.nan,family_size=1)
        rows.extend(local)
    write(pd.DataFrame(rows),'xgb_paired.csv');write(pd.DataFrame(repeat),'xgb_paired_by_repetition.csv')
    ww=weights(y,d);rocs=[];dc=[];cal=[]
    thresholds=np.arange(5,81,dtype=float)/100
    losses={}
    for s in (C,QC,FULL,HBC,HBF):
        p=v['XGB',s].to_numpy()
        o=detailed[detailed.strategy.eq(s)].groupby('patient_id').agg(mean=('p','mean'),n=('p','size')).loc[ids]
        assert (o.n==10).all() and np.max(np.abs(o['mean']-p))<1e-12
        assert abs(metrics(y,p)['auc']-source.loc[s,'auc'])<1e-12
        rocs.append(roc_intervals(p,y,ww).assign(strategy=s))
        scores=(p[:,None]>=thresholds)*(y[:,None]-(1-y[:,None])*thresholds/(1-thresholds))
        losses[s]=scores
        nb=scores.mean(axis=0);z=ww@scores/len(y)
        dc.append(pd.DataFrame(dict(type='model',model=s,reference='',threshold=thresholds,net_benefit=nb,
                                low=np.quantile(z,.025,axis=0),high=np.quantile(z,.975,axis=0))))
    for s,t in [(FULL,C),(FULL,QC),(HBF,HBC)]:
        q=losses[s]-losses[t];delta=ww@q/len(y)
        dc.append(pd.DataFrame(dict(type='paired difference',model=s,reference=t,threshold=thresholds,
                     net_benefit=q.mean(0),low=np.quantile(delta,.025,axis=0),high=np.quantile(delta,.975,axis=0))))
    write(pd.concat(rocs),'xgb_ROC_intervals.csv')
    write(pd.concat(dc),'xgb_DCA_intervals.csv')
    cal=read('calibration.csv').query("algorithm=='XGB' and objective=='auc'").copy()
    cal=cal[cal.strategy.isin([C,QC,FULL,HBC,HBF])]
    z=norm.ppf(.975);n=cal.n;p=cal.observed
    ctr=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    cal['events']=np.rint(n*p).astype(int);cal['wilson_low']=(ctr-half).clip(lower=0);cal['wilson_high']=(ctr+half).clip(upper=1)
    write(cal,'xgb_calibration_bins.csv')
    write(source.loc[[C,QC,FULL,HBC,HBF]].reset_index(),'xgb_prediction_summary.csv')
    print(pd.DataFrame(rows)[['model','reference','delta_auc','ci_low','ci_high','raw_p','holm_p','delta_brier']].to_string(index=False))
def influence_stats():
    path=HERE.parent/'influence'
    data,fields=root_data(ROOT)
    full=[];pred=[];fsel=[]
    for i in range(50):
        folder=path/foldname(i)
        inp=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip')
        assert COOK_ID not in set(inp.patient_id)
        pred.append(inp)
        for m in read_json(folder/'fits.json'):
            fs=m['features']
            fsel.extend(dict(arm=m['arm'],repetition=i//5+1,fold=i%5+1,feature=f) for f in fs)
            full.append(dict(**{k:v for k,v in m.items() if k not in ('features','rule')},repetition=i//5+1,fold=i%5+1,
                             n_inputs=len(fs),rule=json.dumps(m['rule']),features=' | '.join(fs)))
    f=pd.DataFrame(full);pp=pd.concat(pred)
    write(f,'xgb_refit_outer.csv');write(pp,'xgb_refit_predictions.csv.gz')
    test=pp[pp['sample']=='test']
    assert (test.groupby(['arm','patient_id']).size()==10).all() and len(test)==2120
    ids=[s for s in read_json(ROOT/'01_protocol/splits.json')['participant_ids'] if s!=COOK_ID]
    y=data.set_index('Patient_ID').loc[ids,'outcome'].to_numpy(int)
    avg=test.pivot_table(index='patient_id',columns='arm',values='p',aggfunc='mean').loc[ids]
    av=avg.reset_index();av['outcome']=y;write(av,'xgb_refit_mean_oof.csv')
    base=avg.full_training.to_numpy();new=avg.removed_refit.to_numpy()
    a=metrics(y,base);b=metrics(y,new);d=stratified(y)
    gap=f.groupby('arm').gap.mean()
    row={'excluded':COOK_ID,'n':len(y),'training_changed_folds':int(f.query("arm=='removed_refit'").reselected.sum()),
         'before_auc':a['auc'],'after_auc':b['auc'],'before_brier':a['brier'],'after_brier':b['brier'],
         'before_gap':gap.full_training,'after_gap':gap.removed_refit}
    row.update({k:v for k,v in paired(new,base,y,d).items() if k in ['delta_auc','ci_low','ci_high','delta_brier','delta_brier_low','delta_brier_high']})
    write(pd.DataFrame([row]),'xgb_refit_summary.csv')
    freq=pd.DataFrame(fsel).groupby(['feature','arm']).size().unstack(fill_value=0).reindex(fields['Q']+fields['R']+CLIN,fill_value=0)
    freq['difference_folds']=freq.removed_refit-freq.full_training
    write(freq.reset_index(),'xgb_refit_feature_frequency.csv')
    rep=[]
    for (arm,k),part in test.groupby(['arm','repetition']):
        vals=part.set_index('patient_id').loc[ids,'p'].to_numpy()
        tr=pp[(pp['sample']=='train')&pp.arm.eq(arm)&pp.repetition.eq(k)].groupby('patient_id').p.mean().loc[ids].to_numpy()
        m=metrics(y,vals);ta=metrics(y,tr)['auc']
        rep.append(dict(arm=arm,repetition=k,**m,train_auc=ta,train_minus_oof=ta-m['auc']))
    write(pd.DataFrame(rep),'xgb_refit_repetitions.csv');print(row)
if __name__=='__main__':
    original_stats()
    influence_stats()
