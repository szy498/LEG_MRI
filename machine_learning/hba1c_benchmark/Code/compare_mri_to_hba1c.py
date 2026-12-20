"""Append three paired MRI-versus-modelled-HbA1c comparisons to the sealed benchmark.

No estimator is fitted. All inputs are archived AUC-optimized OOF probabilities.
The bootstrap indices and statistical functions are reused from the original run.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, log_loss

from original_statistical_functions import auc_draws, ci, delong_se, holm, logloss_individual, placement


def compare(run, curated, output, benchmark_records):
    RUN = run
    RES = output
    RES.mkdir(parents=True, exist_ok=True)

    def read(path):
        return pd.read_csv(path, float_precision="round_trip")

    def write(frame, name):
        frame.to_csv(RES / (name + ".csv"), index=False, encoding="utf-8-sig")

    rec = benchmark_records
    hb = read(rec/'OOF_PREDICTIONS.csv')
    mlpath=curated/'Detail/OOF_all.csv.gz'
    ml = read(mlpath)
    models=['XGB_HBA1C_AUC_OPT','XGB_Q_AUC_OPT','XGB_R_AUC_OPT','XGB_QR_AUC_OPT']
    names=dict(zip(models,['XGBoost HbA1c only','XGBoost Q','XGBoost R','XGBoost QR']))
    ml=ml[ml.model.isin(models[1:])].copy()
    keys=['repetition','fold','Patient_ID','outcome']
    wide=ml.rename(columns={'patient_id':'Patient_ID'}).pivot(index=keys,columns='model',values='p').reset_index()
    aligned=hb[keys+['outer_id',models[0]]].merge(wide,on=keys,validate='one_to_one')
    assert len(aligned)==1070 and not aligned[models].isna().any().any()
    assert not aligned.duplicated(['Patient_ID','repetition']).any()
    assert aligned.groupby('Patient_ID').size().eq(10).all()
    assert aligned.groupby('Patient_ID').outcome.nunique().eq(1).all()
    assert aligned.groupby(['repetition','fold']).Patient_ID.nunique().shape[0]==50
    splits=json.loads((RUN/'01_protocol/splits.json').read_text('utf-8-sig'))
    curated_splits=json.loads((curated/'splits.json').read_text('utf-8-sig'))
    assert splits==curated_splits
    for f in splits['folds']:
     expected={splits['participant_ids'][i] for i in f['test']}
     assert set(aligned.loc[aligned.outer_id.eq(f['name']),'Patient_ID'])==expected
    labels=dict(zip(splits['participant_ids'],splits['outcomes']))
    assert all(labels[r.Patient_ID]==r.outcome for r in aligned.itertuples())

    # Reconcile every Q/R/QR held-out prediction against the core analysis run.
    raw=read(RUN/'06_statistics/oof_detail.csv.gz')
    strategies={'XGB_Q_AUC_OPT':'Quantitative only','XGB_R_AUC_OPT':'Radiomics only','XGB_QR_AUC_OPT':'Quantitative + Radiomics'}
    for m,s in strategies.items():
     a=raw[(raw.algorithm=='XGB')&(raw.strategy==s)&(raw.objective=='auc')]
     b=ml[ml.model.eq(m)].merge(a,on=['patient_id','repetition','fold','outcome'],validate='one_to_one',suffixes=('_ready','_run'))
     assert len(b)==1070
     np.testing.assert_allclose(b.p_ready,b.p_run,rtol=0,atol=1e-15)
    qr=aligned.merge(hb[keys+[models[3]]],on=keys,validate='one_to_one',suffixes=('_ml','_hb'))
    np.testing.assert_allclose(qr[models[3]+'_ml'],qr[models[3]+'_hb'],rtol=0,atol=1e-15)

    bg=np.load(RUN/'06_statistics/paired_bootstrap.npz',allow_pickle=False)
    ids=bg['participant_ids'].tolist()
    mean=aligned.groupby(['Patient_ID','outcome'],as_index=False)[models].mean().set_index('Patient_ID').loc[ids].reset_index()
    y=mean.outcome.to_numpy(int); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0); n=len(y)
    assert n==107 and len(pos)==56 and len(neg)==51
    ip,ineg=bg['pos_idx'],bg['neg_idx']
    assert ip.shape==(5000,56) and ineg.shape==(5000,51)
    assert np.all(y[ip]==1) and np.all(y[ineg]==0)
    weights=np.array([np.bincount(np.r_[p,q],minlength=n) for p,q in zip(ip,ineg)],float)
    wp,wn=weights[:,pos],weights[:,neg]
    settings=json.loads((RUN/'01_protocol/search.json').read_text('utf-8-sig'))
    assert settings['seed_bootstrap']==20261128 and settings['bootstrap_replicates']==5000
    archived_hb=read(rec/'PARTICIPANT_MEAN_OOF.csv').set_index('Patient_ID').loc[ids]
    for m in [models[0],models[3]]:
     np.testing.assert_allclose(mean[m],archived_hb[m],rtol=0,atol=1e-15)

    u={}; draws={}; perfs=[]; roc=[]
    hbperf=read(rec/'MODEL_PERFORMANCE.csv').set_index('model')
    master=read(RUN/'06_statistics/master.csv')
    for m in models:
     p=mean[m].to_numpy(); U=placement(y,p); u[m]=U
     bs=weights@(p-y)**2/n; ll=weights@logloss_individual(y,p)/n; au=auc_draws(U,wp,wn)
     draws[m]={'auc':au,'brier':bs,'logloss':ll}
     row=dict(model=m,display_name=names[m],n=n,events=int(y.sum()),auc=U.mean(),brier=np.mean((p-y)**2),logloss=logloss_individual(y,p).mean())
     for k,v in draws[m].items(): row[k+'_low'],row[k+'_high']=ci(v)
     np.testing.assert_allclose([row['auc'],row['brier'],row['logloss']],
      [roc_auc_score(y,p),brier_score_loss(y,p),log_loss(y,p)],rtol=0,atol=1e-13)
     ref=hbperf.loc[m] if m in hbperf.index else master[(master.algorithm=='XGB')&(master.strategy==strategies[m])&(master.objective=='auc')].iloc[0]
     np.testing.assert_allclose([row[k] for k in ['auc','auc_low','auc_high','brier','logloss']],ref[['auc','auc_low','auc_high','brier','logloss']].to_numpy(float),rtol=0,atol=1e-12)
     perfs.append(row)
     f,t,th=roc_curve(y,p,drop_intermediate=False)
     roc.extend(dict(model=m,display_name=names[m],fpr=float(a),tpr=float(b),threshold_value=float(c) if np.isfinite(c) else None) for a,b,c in zip(f,t,th))
    performance=pd.DataFrame(perfs).set_index('model')
    pairs=[]; metricrows=[]
    for i,a in enumerate(models[1:],1):
     b=models[0]; U=u[a]-u[b]; delta=U.mean(); se=delong_se(U)
     row=dict(comparison_id=f'E{i}',question='Exploratory MRI-only versus HbA1c probability model',
      holm_family='MRI-only versus XGBoost HbA1c (3)',family_size=3,model_A=a,model_B=b,
      display_comparison=names[a]+' − '+names[b],delong_se=se,raw_p=2*norm.sf(abs(delta)/se))
     for k in ['auc','brier','logloss']:
      row[k+'_A']=performance.loc[a,k];row[k+'_B']=performance.loc[b,k]
      row['delta_'+k]=delta if k=='auc' else row[k+'_A']-row[k+'_B']
      row[k+'_ci_low'],row[k+'_ci_high']=ci(draws[a][k]-draws[b][k])
      for m,tag in [(a,'A'),(b,'B')]:
       row[k+'_'+tag+'_low']=performance.loc[m,k+'_low'];row[k+'_'+tag+'_high']=performance.loc[m,k+'_high']
      metricrows.append(dict(comparison_id=f'E{i}',model_A=a,model_B=b,metric=k,difference=row['delta_'+k],ci_low=row[k+'_ci_low'],ci_high=row[k+'_ci_high'],paired_bootstrap=5000,seed=20261128))
     pairs.append(row)
    new=pd.DataFrame(pairs);new['holm_p']=holm(new.raw_p);new['holm_significant']=new.holm_p<.05
    old=read(rec/'PAIRWISE_DELONG.csv')
    combined=pd.concat([old,new],ignore_index=True,sort=False)
    pd.testing.assert_frame_equal(combined.iloc[:len(old)][old.columns].reset_index(drop=True),old,check_dtype=False)
    write(performance.reset_index(),'NEW_MODEL_PERFORMANCE')
    write(new,'NEW_PAIRED_COMPARISONS');write(combined,'ALL_PAIRED_COMPARISONS')
    write(pd.DataFrame(metricrows),'NEW_PAIRED_BOOTSTRAP')
    write(pd.DataFrame(roc),'FIGURE6A_ROC')
    write(pd.concat([hbperf.reset_index(),performance.loc[models[1:3]].reset_index()],ignore_index=True),'MODEL_PERFORMANCE_UPDATED')
    write(pd.concat([read(rec/'PAIRED_BOOTSTRAP.csv'),pd.DataFrame(metricrows)],ignore_index=True),'ALL_PAIRED_BOOTSTRAP')
    audit=dict(run=RUN.name,n=107,events=56,nonevents=51,
     repetitions=10,outer_folds=50,records_per_model=1070,identical_ids=True,identical_labels=True,
     identical_outer_assignments=True,curated_and_original_MRI_predictions_agree=True,
     archived_HbA1c_and_QR_means_agree=True,bootstrap_replicates=5000,bootstrap_seed=20261128,
     bootstrap_source=str(RUN/'06_statistics/paired_bootstrap.npz'),
     old_comparisons_preserved=11,old_family_sizes=[2,9],new_family_size=3,
     sources=[str(mlpath),str(rec/'OOF_PREDICTIONS.csv'),str(RUN/'06_statistics/oof_detail.csv.gz')])
    (RES/'Verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(performance[['auc','auc_low','auc_high','brier','logloss']].to_string())
    print(new[['comparison_id','delta_auc','auc_ci_low','auc_ci_high','raw_p','holm_p','delta_brier','brier_ci_low','brier_ci_high','delta_logloss','logloss_ci_low','logloss_ci_high']].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--curated", required=True, type=Path,
                        help="Local 03_Source_Data_and_Audit directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--benchmark-records", type=Path,
                        help="Local directory with the benchmark prediction and summary tables")
    args = parser.parse_args()
    records = args.benchmark_records or args.run / "hba1c_benchmark" / "Records"
    compare(args.run, args.curated, args.output, records)
