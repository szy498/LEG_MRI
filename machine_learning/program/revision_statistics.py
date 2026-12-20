"""Aggregate participant-aligned predictions and compute paired inference and generalization metrics."""
from revision_design import *
from fold_outputs import fold_records, probabilities
from statistics_rf import metrics,spread,holm,measures,resample
from sklearn.metrics import roc_curve
from scipy.stats import norm
from collections import Counter

KEY=['algorithm','strategy','objective']
def gather(root):
    allrows=[];oof=[];training=[];decisions=[]
    for i in range(50):
        fold=foldname(i);tag={'repetition':i//5+1,'fold':i%5+1}
        sel=read_json(root/'04_models'/fold/'inner_decision.json')
        decisions.append(pd.read_csv(root/'04_models'/fold/'inner_RF_decision_table.csv').assign(**tag))
        for alg in GRID:
            folder=root/'04_models'/fold/alg
            rr=[dict(row,original_key=row['strategy'],origin='current',selection_route=strategy_route(alg,row['strategy'])) for row in fold_records(folder)]
            if alg=='RF':
                for name,picked in sel.items():
                    r=next(r for r in rr if r['strategy']==picked and r['objective']=='auc')
                    rr.append(dict(r,strategy=name,chosen_route=picked+' / '+r['chosen_route']))
            allrows.extend(dict(row,algorithm=alg,**tag) for row in rr)
            mapped=pd.DataFrame([dict(src=r['original_key'],objective=r['objective'],strategy=r['strategy']) for r in rr])
            folder=root/'04_models'/fold/alg
            for target,f in [(oof,'oof'),(training,'train')]:
                df=probabilities(folder,f).rename(columns={'strategy':'src'})
                target.append(df.merge(mapped,on=['src','objective']).drop(columns='src').assign(algorithm=alg,**tag))
    return pd.concat(oof,ignore_index=True),pd.concat(training,ignore_index=True),pd.DataFrame(allrows),pd.concat(decisions,ignore_index=True)

def stratified(y):
    rng=np.random.default_rng(20261128);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    ix=rng.choice(pos,(5000,len(pos)));jx=rng.choice(neg,(5000,len(neg)))
    wp=np.array([np.bincount(s,minlength=len(y))[pos] for s in ix],float)
    wn=np.array([np.bincount(s,minlength=len(y))[neg] for s in jx],float)
    return pos,neg,ix,jx,wp,wn

def paired(estim,paths,draws,brier_draws,perf,reps,out):
    rows=[];repeat_rows=[]
    performance=perf.set_index(KEY)
    repeated=reps.set_index(KEY+['repetition']).auc
    for fam,comps in paired_families().items():
        for alg,a,ref_alg,b in comps:
            k=(alg,a,'auc');j=(ref_alg,b,'auc');delta=estim[k]-estim[j]
            dp=paths[k][0]-paths[j][0];dn=paths[k][1]-paths[j][1]
            se=np.sqrt(np.var(dp,ddof=1)/len(dp)+np.var(dn,ddof=1)/len(dn))
            p=2*norm.sf(abs(delta)/se) if se>1e-14 else float(abs(delta)<1e-14)
            lo,hi=np.percentile(draws[k]-draws[j],[2.5,97.5])
            blo,bhi=np.percentile(brier_draws[k]-brier_draws[j],[2.5,97.5])
            change=repeated.loc[k]-repeated.loc[j]
            label=dict(family=fam,algorithm=alg,model=a,reference_algorithm=ref_alg,reference=b)
            rows.append(dict(**label,model_auc=estim[k],reference_auc=estim[j],delta_auc=delta,ci_low=lo,ci_high=hi,DeLong_SE=se,raw_p=p,bootstrap_n=5000,
                       delta_brier=performance.loc[k,'brier']-performance.loc[j,'brier'],delta_brier_low=blo,delta_brier_high=bhi,
                       better=int((change>1e-12).sum()),tied=int((change.abs()<=1e-12).sum()),worse=int((change< -1e-12).sum())))
            repeat_rows.extend(dict(**label,repetition=i,delta_auc=v) for i,v in change.items())
    df=pd.DataFrame(rows);df['holm_p']=df.groupby('family').raw_p.transform(holm);df['holm_significant']=df.holm_p<.05
    csv(df,out/'paired.csv')
    csv(repeat_rows,out/'all_paired_repetitions.csv')
    ms={key:pd.DataFrame(np.nan,index=CORE,columns=CORE) for key in ['delta_auc','raw_p','holm_p']}
    for key,d in ms.items():np.fill_diagonal(d.values,0. if key=='delta_auc' else 1.)
    for r in df[df.family=='Core strategies'].itertuples():
        for key,d in ms.items():
            val=getattr(r,key);d.loc[r.model,r.reference]=val;d.loc[r.reference,r.model]=-val if key=='delta_auc' else val
    for key,d in ms.items():csv(d.rename_axis('row_minus_column').reset_index(),out/('matrix_'+key+'.csv'))
    return df

def calc(root):
    root=Path(root);out=root/'06_statistics';out.mkdir(exist_ok=True);frame,fields=root_data(root)
    sp=read_json(root/'01_protocol/splits.json');ids=sp['participant_ids'];expected=pd.DataFrame([(i//5+1,i%5+1,ids[j]) for i,f in enumerate(sp['folds']) for j in f['test']],columns=['repetition','fold','patient_id'])
    pred,train,models,dec=gather(root);csv(dec,out/'inner_RF_decisions.csv')
    assert len(pred.merge(expected,on=['repetition','fold','patient_id']))==len(pred)
    assert not pred.duplicated(KEY+['repetition','patient_id']).any() and pred.groupby(KEY+['patient_id']).size().eq(10).all()
    assert np.array_equal(pred.patient_id.map(frame.set_index('Patient_ID').outcome),pred.outcome)
    pred['class_at_050']=(pred.p>=.5).astype(int);csv(pred,out/'oof_detail.csv.gz')
    avg=pred.groupby(KEY+['patient_id','outcome'],as_index=False).p.mean();csv(avg,out/'oof_mean.csv.gz')
    fp=pred.groupby(KEY+['repetition','fold']);fold_stats=[]
    for key,g in fp:
        y=g.outcome.to_numpy(int);p=g.p.to_numpy(float);a,l=measures(y,p);pr=p>=.5
        fold_stats.append(dict(zip(KEY+['repetition','fold'],key),n_test=len(g),events_test=y.sum(),fold_test_auc=a,test_logloss=l,
               test_brier=np.mean((p-y)**2),test_accuracy=(pr==y).mean(),test_sensitivity=pr[y==1].mean(),test_specificity=1-pr[y==0].mean()))
    folds=models.merge(pd.DataFrame(fold_stats),on=KEY+['repetition','fold'],validate='one_to_one')
    assert np.max(abs(folds.fold_test_auc-folds.test_auc))<1e-12
    for col in ['parameters','rule','features']:folds[col]=folds[col].map(lambda x:json.dumps(x,ensure_ascii=False))
    csv(folds,out/'outer_models.csv.gz')
    train_rep=train.groupby(KEY+['repetition','patient_id','outcome'],as_index=False).p.mean();del train
    repl=[]
    train_auc={k:measures(g.outcome.to_numpy(),g.p.to_numpy())[0] for k,g in train_rep.groupby(KEY+['repetition'])}
    for k,g in pred.groupby(KEY+['repetition']):
        m=metrics(g.outcome,g.p);ta=train_auc[k];repl.append(dict(zip(KEY+['repetition'],k),**m,training_auc=ta,train_minus_oof=ta-m['auc']))
    reps=pd.DataFrame(repl);csv(reps,out/'repetitions.csv')
    distr=[]
    for k,g in reps.groupby(KEY):
        for col in ['auc','accuracy','sensitivity','specificity','balanced_accuracy','brier','logloss','calibration_intercept','calibration_slope','training_auc','train_minus_oof']:
            distr.append(dict(zip(KEY,k),metric=col,**spread(g[col])))
    csv(distr,out/'repeat_distributions.csv')
    y=frame.set_index('Patient_ID').loc[ids,'outcome'].to_numpy(int);d=stratified(y);pos,neg=d[:2]
    master=[];draws={};brier_draws={};paths={};aucs={};roc=[];cal=[];dca=[];influence=[]
    for k,g in avg.groupby(KEY):
        g=g.set_index('patient_id').loc[ids];assert np.array_equal(g.outcome,y)
        p=g.p.to_numpy(float);m=metrics(y,p);b=resample(p,y,d);tag=dict(zip(KEY,k))
        for col,vals in b.items():m[col+'_low'],m[col+'_high']=np.percentile(vals,[2.5,97.5])
        draws[k]=b['auc'];brier_draws[k]=b['brier'];aucs[k]=m['auc']
        u=(p[pos,None]>p[None,neg]).astype(float)+.5*(p[pos,None]==p[None,neg])
        paths[k]=u.mean(axis=1),u.mean(axis=0)
        for ix,v in zip([pos,neg],paths[k]):
            change=(m['auc']-v)/(len(ix)-1)
            influence.extend(dict(**tag,patient_id=ids[j],delta_after_omission=val,auc_after_omission=m['auc']+val) for j,val in zip(ix,change))
        f,t,_=roc_curve(y,p);roc.extend(dict(**tag,fpr=a,tpr=b) for a,b in zip(f,t))
        bins=np.searchsorted(np.unique(np.quantile(p,np.linspace(0,1,6)))[1:-1],p)
        for v in np.unique(bins):
            sel=bins==v;cal.append(dict(**tag,bin=int(v)+1,n=sel.sum(),predicted=p[sel].mean(),observed=y[sel].mean()))
        for th in np.round(np.arange(.05,.801,.01),2):
            cl=p>=th;w=th/(1-th);dca.append(dict(**tag,threshold=th,net_benefit=(np.sum(cl&(y==1))-w*np.sum(cl&(y==0)))/len(y),treat_all=y.mean()-(1-y.mean())*w,treat_none=0.))
        master.append(dict(**tag,n=len(y),events=y.sum(),**m))
    perf=pd.DataFrame(master).merge(models.groupby(KEY).agg(mean_train_auc=('train_auc','mean'),mean_outer_test_auc=('test_auc','mean'),
          mean_train_test_gap=('fold_gap','mean'),mean_inputs=('n_total','mean'),mean_Q=('nQ','mean'),mean_R=('nR','mean'),mean_inner_auc=('inner_auc','mean')).reset_index(),on=KEY)
    aucdist=pd.DataFrame([dict(zip(KEY,k),**{'repeat_auc_'+v:x for v,x in spread(g.auc).items()}) for k,g in reps.groupby(KEY)])
    perf=perf.merge(aucdist,on=KEY);csv(perf,out/'master.csv');csv(roc,out/'roc.csv');csv(cal,out/'calibration.csv');csv(dca,out/'dca.csv');csv(influence,out/'participant_influence.csv.gz')
    paired_table=paired(aucs,paths,draws,brier_draws,perf,reps,out)
    focus=[];repeat_changes=[]
    rf=perf.query("algorithm=='RF' and objective=='auc'").set_index('strategy')
    by_rep=reps.query("algorithm=='RF' and objective=='auc'").pivot(index='repetition',columns='strategy',values='auc')
    for name in [FULL,RC]:
        record=paired_table[(paired_table.family=='Core strategies')&(paired_table.model==name)&(paired_table.reference==QC)].iloc[0].to_dict()
        change=by_rep[name]-by_rep[QC]
        bdiff=brier_draws['RF',name,'auc']-brier_draws['RF',QC,'auc']
        lo,hi=np.percentile(bdiff,[2.5,97.5])
        focus.append(dict(record,model_auc=rf.loc[name,'auc'],reference_auc=rf.loc[QC,'auc'],
             delta_brier=rf.loc[name,'brier']-rf.loc[QC,'brier'],delta_brier_low=lo,delta_brier_high=hi,
             better=int((change>1e-12).sum()),tied=int((change.abs()<=1e-12).sum()),worse=int((change< -1e-12).sum())))
        repeat_changes.extend(dict(model=name,reference=QC,repetition=i,delta_auc=v) for i,v in change.items())
    csv(focus,out/'radiomics_focus.csv');csv(repeat_changes,out/'radiomics_focus_repetitions.csv')
    np.savez_compressed(out/'paired_bootstrap.npz',participant_ids=np.array(ids),pos_idx=d[2],neg_idx=d[3],**{'__'.join(k):a for k,a in draws.items()})
    print(f'已汇总 {len(perf)} 个算法/策略/目标、{len(folds)} 条外层记录和 {len(pred)} 次折外预测。',flush=True)
if __name__=='__main__':calc(sys.argv[1])
