"""Outer-test path-dependent TreeSHAP in raw log-odds; within-fold permutation AUC losses."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'program'))
from revision_design import FULL,HBF,CLIN,HBA,foldname,read_json,root_data,family
from selection import auc_fast
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit
from scipy.stats import rankdata
from itertools import combinations
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

OUT=HERE.parent/'statistics'
OUT.mkdir(exist_ok=True)
def write(df,name):
    df.to_csv(OUT/name,index=False,float_format='%.17g')
def rank_agreement(folds):
    comparisons=[]
    for s,group in folds.groupby('strategy'):
        for n in (3,5):
            panels={k:set(g.loc[g[f'top{n}'].eq(1),'feature']) for k,g in group.groupby('outer_fold')}
            for a,b in combinations(panels,2):
                both=panels[a]&panels[b]
                either=panels[a]|panels[b]
                comparisons.append(dict(strategy=s,top_n=n,fold_a=a,fold_b=b,common=len(both),
                    jaccard=len(both)/len(either) if either else np.nan,identical=panels[a]==panels[b]))
    detail=pd.DataFrame(comparisons)
    write(detail,'xgb_rank_agreement_by_pair.csv.gz')
    summary=detail.groupby(['strategy','top_n']).agg(pairs=('jaccard','size'),jaccard_mean=('jaccard','mean'),
          jaccard_median=('jaccard','median'),jaccard_q1=('jaccard',lambda x:x.quantile(.25)),
          jaccard_q3=('jaccard',lambda x:x.quantile(.75)),identical_sets=('identical','sum'),
          identical_set_fraction=('identical','mean')).reset_index()
    write(summary,'xgb_rank_agreement.csv')
def explain(i):
    data,fields=root_data(ROOT)
    test=read_json(ROOT/'01_protocol/splits.json')['folds'][i]['test']
    part=data.iloc[test];ids=part.Patient_ID.to_numpy();y=part.outcome.to_numpy(int)
    d=ROOT/'04_models'/foldname(i)/'XGB'
    external=pd.read_csv(d/'v23/oof.csv.gz',float_precision='round_trip')
    rng=np.random.default_rng(8100+i)
    perms=[rng.permutation(len(y)) for _ in range(10)]
    foldrows=[];shaprows=[];permutations=[];audit=[]
    for m in read_json(d/'v23/models.json'):
        s=m['strategy']
        if s not in (FULL,HBF):continue
        tag=dict(algorithm='XGB',strategy=s,route='Independent',objective='auc',repetition=i//5+1,fold=i%5+1,
                 outer_fold=foldname(i),model_id=m['model_id'])
        features=m['features']
        b=joblib.load(d/(m['model_id']+'.joblib'))
        assert features==b['features']
        z=b['imputer'].transform(part[features].to_numpy(float)).astype(np.float32)
        booster=b['model'].get_booster();mat=xgb.DMatrix(z,nthread=1)
        phi=booster.predict(mat,pred_contribs=True,approx_contribs=False)
        margin=booster.predict(mat,output_margin=True)
        p=external.loc[external.strategy.eq(s)].set_index('patient_id').loc[ids,'p'].to_numpy()
        recon=np.max(np.abs(expit(phi.astype(float).sum(axis=1))-p))
        pred_err=np.max(np.abs(booster.predict(mat)-p))
        margin_err=np.max(np.abs(phi.astype(float).sum(axis=1)-margin))
        if max(recon,pred_err)>2e-6 or margin_err>2e-5:
            raise ValueError((foldname(i),s,recon,pred_err,margin_err))
        audit.append(dict(**tag,n_test=len(ids),max_probability_error=pred_err,max_SHAP_probability_error=recon,
                          max_SHAP_margin_error=margin_err))
        absmean=np.abs(phi[:,:-1].astype(float)).mean(axis=0)
        # Midranks share ties. Zero-contribution inputs have no positive importance rank.
        ranks=rankdata(-absmean,method='average')
        baseline=auc_fast(y,p)
        for j,f in enumerate(features):
            batch=np.tile(z,(10,1,1))
            for k,ix in enumerate(perms):batch[k,:,j]=z[ix,j]
            pp=b['model'].predict_proba(batch.reshape(-1,len(features)))[:,1].reshape(10,len(ids))
            drops=[baseline-auc_fast(y,v) for v in pp]
            foldrows.append(dict(**tag,feature=f,selected=1,mean_abs_shap=absmean[j],
                     mean_signed_shap=phi[:,j].astype(float).mean(),shap_rank=ranks[j] if absmean[j]>0 else np.nan,
                     top3=int(absmean[j]>0 and ranks[j]<=3),top5=int(absmean[j]>0 and ranks[j]<=5),
                     mean_auc_drop=np.mean(drops),permutation_sd_within_fold=np.std(drops,ddof=1)))
            permutations.extend(dict(**tag,feature=f,permutation=k+1,auc_drop=drop) for k,drop in enumerate(drops))
            shaprows.append(pd.DataFrame(dict(**tag,patient_id=ids,outcome=y,feature=f,
                  raw_value=part[f].to_numpy(),shap=phi[:,j],base_log_odds=phi[:,-1],predicted_log_odds=margin,
                  saved_oof_probability=p)))
    return foldrows,pd.concat(shaprows),permutations,audit
def main():
    data,fields=root_data(ROOT)
    with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(explain,range(50)))
    selected=pd.DataFrame([r for rows,_,__,___ in results for r in rows])
    obs=pd.concat([x[1] for x in results],ignore_index=True)
    write(obs,'xgb_heldout_SHAP.csv.gz')
    write(pd.DataFrame([r for _,__,rows,___ in results for r in rows]),'xgb_permutation_draws.csv.gz')
    audit=pd.DataFrame([r for _,__,___,rows in results for r in rows]);write(audit,'xgb_model_reconstruction.csv')
    all_rows=[];all_ranks=[]
    for s in (FULL,HBF):
        fs=fields['Q']+fields['R']+CLIN+([HBA] if s==HBF else [])
        folds=audit[audit.strategy.eq(s)].drop(columns=['max_probability_error','max_SHAP_probability_error','max_SHAP_margin_error'])
        complete=folds.merge(pd.DataFrame({'feature':fs}),how='cross').merge(
            selected[selected.strategy.eq(s)],on=['algorithm','strategy','route','objective','repetition','fold','outer_fold','model_id','feature'],how='left')
        for col in ['selected','top3','top5','mean_abs_shap','mean_signed_shap','mean_auc_drop']:
            complete[col]=complete[col].fillna(0)
        complete['domain']=complete.feature.map(lambda f:'Quantitative' if f in fields['Q'] else
                  'Clinical' if f in CLIN else 'HbA1c' if f==HBA else family(f))
        all_rows.append(complete)
        for (dom,f),g in complete.groupby(['domain','feature']):
            yes=g[g.selected.eq(1)];rk=yes.shap_rank.dropna()
            all_ranks.append(dict(strategy=s,domain=dom,feature=f,selected_folds=len(yes),selection_frequency=len(yes)/50,
               positive_shap_folds=len(rk),shap_top3_folds=int(g.top3.sum()),shap_top5_folds=int(g.top5.sum()),
               top3_frequency=g.top3.mean(),top5_frequency=g.top5.mean(),abs_shap_all_folds=g.mean_abs_shap.mean(),
               abs_shap_pooled_heldout=np.average(g.mean_abs_shap,weights=g.n_test),
               abs_shap_when_selected=yes.mean_abs_shap.mean(),abs_shap_fold_sd=g.mean_abs_shap.std(),
               abs_shap_fold_q1=g.mean_abs_shap.quantile(.25),abs_shap_fold_q3=g.mean_abs_shap.quantile(.75),
               rank_median=rk.median(),rank_q1=rk.quantile(.25),rank_q3=rk.quantile(.75),
               permutation_mean_all_folds=g.mean_auc_drop.mean(),permutation_sd_all_folds=g.mean_auc_drop.std(),
               permutation_q1=g.mean_auc_drop.quantile(.25),permutation_q3=g.mean_auc_drop.quantile(.75),
               permutation_mean_when_selected=yes.mean_auc_drop.mean()))
    folds=pd.concat(all_rows,ignore_index=True);write(folds,'xgb_importance_by_fold.csv.gz')
    rank_agreement(folds)
    rank=pd.DataFrame(all_ranks)
    rank.insert(1,'global_SHAP_rank',rank.groupby('strategy').abs_shap_all_folds.rank(method='min',ascending=False).where(rank.abs_shap_all_folds.gt(0)))
    write(rank.sort_values(['strategy','global_SHAP_rank','feature']),'xgb_rank_stability.csv')
    keys=['strategy','patient_id','feature']
    participant=obs.groupby(keys).agg(repeats_selected=('shap','size'),total_shap=('shap','sum')).reset_index()
    participant['mean_shap']=participant.total_shap/10
    write(participant.drop(columns='total_shap'),'xgb_patient_SHAP_mean.csv.gz')
    groups={'IMAT-related ratios':lambda f:f in ['IMAT_to_Muscle_Ratio_pct','IMAT_pct_Tissue','IMAT_Fraction_pct'],
           'SMFF P25':lambda f:f=='SMFF_25perc','Muscle sphericity':lambda f:f=='Muscle_original_shape_Sphericity',
           'IMAT sphericity':lambda f:f=='IMAT_original_shape_Sphericity','Any GLCM':lambda f:'_glcm_' in f,
           'Age':lambda f:f=='Age','BMI':lambda f:f=='BMI'}
    focus=[]
    for (s,outer),g in folds.groupby(['strategy','outer_fold']):
        for category,rule in groups.items():
            v=g[g.feature.map(rule)]
            focus.append(dict(strategy=s,outer_fold=outer,group=category,any_selected=int(v.selected.any()),
                any_top3=int(v.top3.any()),any_top5=int(v.top5.any()),n_selected=int(v.selected.sum()),
                sum_mean_abs_shap=v.mean_abs_shap.sum()))
    focus=pd.DataFrame(focus)
    write(focus,'xgb_focus_by_fold.csv')
    write(focus.groupby(['strategy','group']).agg(selected_folds=('any_selected','sum'),top3_folds=('any_top3','sum'),
          top5_folds=('any_top5','sum'),mean_abs_SHAP_sum=('sum_mean_abs_shap','mean')).reset_index(),'xgb_focus_summary.csv')
    print(rank[rank.strategy.eq(FULL)].nsmallest(6,'global_SHAP_rank')[['feature','selected_folds','shap_top3_folds','shap_top5_folds']].to_string(index=False))
    print('Explained',len(audit),'models;',len(obs),'feature contributions;',audit.max_SHAP_probability_error.max())
if __name__=='__main__':main()
