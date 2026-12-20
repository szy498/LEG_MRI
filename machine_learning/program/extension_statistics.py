"""Cohort summaries for the continuous marker, selection behavior, candidate ablation and Cook's D refits."""
from revision_statistics import stratified
from revision_design import *
from statistics_rf import metrics,resample
from sklearn.metrics import roc_auc_score,roc_curve
from collections import Counter

def marker(frame,out):
    observed=frame[['Patient_ID','outcome',HBA]].dropna().sort_values('Patient_ID')
    y=observed.outcome.to_numpy(int);value=observed[HBA].to_numpy(float)
    row=dict(strategy='HbA1c only',measure='Observed continuous HbA1c',n=len(y),events=int(y.sum()),missing=len(frame)-len(y),auc=np.nan,auc_low=np.nan,auc_high=np.nan)
    curve=pd.DataFrame(columns=['fpr','tpr','threshold'])
    if len(np.unique(y))==2:
        pos,neg,_,_,wp,wn=stratified(y)
        pair=value[pos,None]-value[None,neg]
        u=(pair>0)+.5*(pair==0)
        boot=np.einsum('bi,ij,bj->b',wp,u,wn,optimize=True)/(len(pos)*len(neg))
        lo,hi=np.percentile(boot,[2.5,97.5])
        row.update(auc=roc_auc_score(y,value),auc_low=lo,auc_high=hi)
        f,t,h=roc_curve(y,value);curve=pd.DataFrame(dict(fpr=f,tpr=t,threshold=h))
    csv([row],out/'hba1c_marker.csv');csv(curve,out/'hba1c_marker_roc.csv');csv(observed,out/'hba1c_marker_values.csv')

def selection_behavior(models,fields,out):
    rows=[]
    for r in models.itertuples():
        core=r.strategy.split(' | ')[0]
        if core not in R_GROUPS:continue
        names=set(json.loads(r.features)).intersection(fields['R'])
        m,i=SPHERICITY
        rows.append(dict(algorithm=r.algorithm,strategy=r.strategy,core=core,selection_route=strategy_route(r.algorithm,r.strategy),
            objective=r.objective,repetition=r.repetition,fold=r.fold,muscle=int(m in names),imat=int(i in names),
            both=int(set(SPHERICITY)<=names),exact_pair=int(set(SPHERICITY)==names),zero_R=int(not names),n_R=len(names),
            shape_win=int(r.chosen_route=='shape'),firstorder_win=int(r.chosen_route=='firstorder'),glcm_win=int(r.chosen_route=='glcm'),
            zero_rule=int(r.chosen_route=='zero'),winning_rule=r.chosen_route,test_auc=r.test_auc,test_brier=r.test_brier,n_test=r.n_test))
    fold=pd.DataFrame(rows);keys=['algorithm','strategy','core','selection_route','objective']
    cols=['muscle','imat','both','exact_pair','zero_R','shape_win','firstorder_win','glcm_win','zero_rule']
    agg=fold.groupby(keys).agg(folds=('fold','size'),**{col:(col,'sum') for col in cols})
    conditional=fold[fold.both==1].groupby(keys).agg(mean_test_auc_on_joint_folds=('test_auc','mean'),mean_test_brier_on_joint_folds=('test_brier','mean'))
    agg=agg.join(conditional).reset_index()
    for col in cols:agg[col+'_rate']=agg[col]/agg.folds
    agg['muscle_available']=SPHERICITY[0] in fields['R'];agg['imat_available']=SPHERICITY[1] in fields['R']
    csv(fold,out/'sphericity_folds.csv');csv(agg,out/'sphericity_summary.csv')

def ablation(root,out):
    perf=pd.read_csv(out/'master.csv').query("algorithm=='RF' and objective=='auc'").set_index('strategy')
    stable=pd.read_csv(out/'jaccard.csv').query("algorithm=='RF' and objective=='auc' and domain=='R'").set_index('strategy')
    avg=pd.read_csv(out/'oof_mean.csv.gz',float_precision='round_trip').query("algorithm=='RF' and objective=='auc'")
    rows=[]
    for core in [RC,FULL]:
        a,b=nominated(core),ablated(core);ca=perf.loc[a];cb=perf.loc[b]
        pivot=avg[avg.strategy.isin([a,b])].pivot(index=['patient_id','outcome'],columns='strategy',values='p').sort_index()
        y=pivot.index.get_level_values('outcome').to_numpy();d=stratified(y)
        za=resample(pivot[a].to_numpy(),y,d);zb=resample(pivot[b].to_numpy(),y,d)
        lo,hi=np.percentile(za['auc']-zb['auc'],[2.5,97.5]);bl,bh=np.percentile(za['brier']-zb['brier'],[2.5,97.5])
        rows.append(dict(algorithm='RF',strategy=core,reference=ablated(core),updated=nominated(core),original_auc=cb.auc,updated_auc=ca.auc,
            delta_auc=ca.auc-cb.auc,ci_low=lo,ci_high=hi,original_brier=cb.brier,updated_brier=ca.brier,delta_brier=ca.brier-cb.brier,
            delta_brier_low=bl,delta_brier_high=bh,original_mean_R=cb.mean_R,updated_mean_R=ca.mean_R,delta_mean_R=ca.mean_R-cb.mean_R,
            original_R_jaccard=stable.loc[b,'mean'],updated_R_jaccard=stable.loc[a,'mean'],delta_R_jaccard=stable.loc[a,'mean']-stable.loc[b,'mean']))
    csv(rows,out/'nomination_ablation.csv')

def influence(root,fields,out):
    src=root/'07_influence_refit';status=read_json(src/'status.json');csv([status],out/'refit_status.csv')
    if not status['applicable']:return
    points=[];fits=[]
    for i in range(50):
        p=src/foldname(i);tag=dict(repetition=i//5+1,fold=i%5+1)
        points.append(pd.read_csv(p/'probabilities.csv.gz',float_precision='round_trip',dtype={'patient_id':str}).assign(**tag))
        for mode,group in read_json(p/'fits.json').items():
            for r in group:fits.append(dict(**r,analysis=mode,**tag))
    pts=pd.concat(points,ignore_index=True);assert not pts.patient_id.eq(COOK_ID).any()
    test=pts[pts['sample']=='test'].copy()
    assert test.groupby(['strategy','analysis','patient_id']).size().eq(10).all()
    fits=pd.DataFrame(fits);rows=[];features=[];reps=[]
    universe=fields['Q']+fields['raw_R']+CLIN
    for strategy,g in test.groupby('strategy'):
        avg=g.groupby(['patient_id','outcome','analysis']).p.mean().unstack('analysis').sort_index()
        y=avg.index.get_level_values('outcome').to_numpy();d=stratified(y);meas={}
        for mode in ['full_training','removed_refit']:
            z=avg[mode].to_numpy();m=metrics(y,z);b=resample(z,y,d)
            fr=fits[(fits.strategy==strategy)&(fits.analysis==mode)]
            freq=Counter(f for v in fr.features for f in v)
            features.extend(dict(strategy=strategy,analysis=mode,feature=f,folds=50,selected_folds=freq[f],frequency=freq[f]/50) for f in universe)
            meas[mode]=(m,b,fr.fold_gap.mean())
        m0,b0,g0=meas['full_training'];m1,b1,g1=meas['removed_refit']
        l,h=np.percentile(b1['auc']-b0['auc'],[2.5,97.5]);bl,bh=np.percentile(b1['brier']-b0['brier'],[2.5,97.5])
        rows.append(dict(algorithm='RF',strategy=strategy,excluded=COOK_ID,n=len(avg),before_auc=m0['auc'],after_auc=m1['auc'],
               delta_auc=m1['auc']-m0['auc'],ci_low=l,ci_high=h,before_brier=m0['brier'],after_brier=m1['brier'],delta_brier=m1['brier']-m0['brier'],
               delta_brier_low=bl,delta_brier_high=bh,before_gap=g0,after_gap=g1,delta_gap=g1-g0))
        for (mode,rep),rr in g.groupby(['analysis','repetition']):
            reps.append(dict(strategy=strategy,analysis=mode,repetition=rep,**metrics(rr.outcome.to_numpy(),rr.p.to_numpy())))
    csv(rows,out/'refit_summary.csv');csv(reps,out/'refit_repetitions.csv');csv(features,out/'refit_feature_frequency.csv.gz')
    fits['features']=fits.features.map(json.dumps);fits['rule']=fits.rule.map(json.dumps)
    csv(fits,out/'refit_outer.csv.gz');csv(test,out/'refit_oof.csv.gz')
    csv(pts[pts['sample']=='train'],out/'refit_train.csv.gz')

def xgb_screening(root,out):
    records=[]
    for i in range(50):
        base=root/'04_models'/foldname(i)/'XGB'
        lookup={}
        for source,path in [('shared cache',base/'inner_candidate_scores.csv.gz'),('additional scores',base/'v23/new_inner_scores.csv.gz')]:
            for r in pd.read_csv(path,float_precision='round_trip').itertuples():
                rule=tuple(json.loads(r.spec))
                if rule[0]=='radiomics' and rule[2]=='auc':
                    lookup[rule,r.classifier_index]=(r,source)
        wins={r['strategy']:(tuple(r['rule']),r['parameter_index']) for r in read_json(base/'v23/models.json') if r['strategy'] in R_GROUPS}
        nominees=set()
        for group in R_GROUPS:
            for fam in ['zero','lasso','global_oob',*R_FAMILIES]:
                candidates=[rule for (rule,k) in lookup if k==0 and rule[1]==group and rule[3]==fam]
                if candidates:
                    def order(rule):
                        row=lookup[rule,0][0]
                        return (-round(row.mean_inner_AUC,12),round(row.mean_inner_logloss,12),row.mean_inputs,rule[4:])
                    nominees.add(min(candidates,key=order))
        for (rule,k),(row,source) in lookup.items():
            is_finalist=rule in nominees
            if k==0 or is_finalist:
                records.append(dict(algorithm='XGB',selection_route='Independent',strategy=rule[1],repetition=i//5+1,fold=i%5+1,
                     rule=row.spec,family=rule[3],reference_config=(k==0),family_finalist=is_finalist,winner=wins[rule[1]]==(rule,k),parameter_index=k,
                     mean_inner_AUC=row.mean_inner_AUC,mean_inner_logloss=row.mean_inner_logloss,mean_inputs=row.mean_inputs,source=source))
    csv(records,out/'xgb_inner_screening.csv.gz')

def run(root):
    root=Path(root);out=root/'06_statistics';frame,fields=root_data(root)
    marker(frame,out);selection_behavior(pd.read_csv(out/'outer_models.csv.gz'),fields,out)
    ablation(root,out);influence(root,fields,out);xgb_screening(root,out)
    print('已汇总 HbA1c 单指标、球形度、三条提名消融及高影响个体重拟合。',flush=True)

if __name__=='__main__':run(sys.argv[1])
