from common import *
from statistics_rf import metrics,holm,spread
from forest import measures
from scipy.stats import norm
from sklearn.metrics import roc_curve
from protocol import GRID

SHEET_TABLES={}
def export(name,rows):
    t=rows.copy() if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    save(t,RECORDS/(name+'.csv'))
    return t
def ci(x):
    return tuple(np.percentile(x,[2.5,97.5],axis=0))
def placement(y,score):
    pos=score[y==1,None];neg=score[None,y==0]
    return np.greater(pos,neg).astype(float)+.5*np.equal(pos,neg)
def logloss_individual(y,p):
    p=np.clip(p,1e-15,1-1e-15)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))
def delong_se(u):
    return np.sqrt(u.mean(axis=1).var(ddof=1)/u.shape[0]+u.mean(axis=0).var(ddof=1)/u.shape[1])
def auc_draws(u,wp,wn):
    return np.einsum('bi,ij,bj->b',wp,u,wn,optimize=True)/u.size
def compare_pairs(names,historical):
    x=lambda s:key('XGB',s)
    memberships=[('A1','A','Biomarker discrimination (2)',x('QR'),RAW,'MRI-only vs measured HbA1c'),('A2','A','Biomarker discrimination (2)',x('QRC'),RAW,'MRI plus Clinical vs measured HbA1c')]
    fam='Probability increments (9)'
    for num,alg in enumerate(('LR','RF','XGB'),1):
        memberships.append(('B'+str(num),'B',fam,key(alg,'C_HBA1C'),key(alg,'C'),'HbA1c added to Clinical'))
    memberships.extend([('C1','C',fam,x('QRC_HBA1C'),x('C_HBA1C'),'MRI added to Clinical+HbA1c'),('D1','D',fam,x('QRC_HBA1C'),x('QRC'),'HbA1c added to Quantitative+Radiomics+Clinical')])
    existing={(a,b) for _,_,_,a,b,_ in memberships}
    for row in historical.itertuples():
        a=key(row.algorithm,CODES[row.model]);b=key(row.reference_algorithm,CODES[row.reference])
        if (a,b) not in existing:
            memberships.append(('H'+str(sum(t[1]=='Historical' for t in memberships)+1),'Historical',fam,a,b,'Originally specified RF imaging increment over Clinical+HbA1c'))
    return memberships

def main():
    folds=sorted(FOLDS.glob('rep*_fold*'));assert len(folds)==50
    cfg=pd.concat([read(f/'model_configurations.csv') for f in folds],ignore_index=True)
    allp=pd.concat([read(f/'probabilities.csv.gz') for f in folds],ignore_index=True)
    scores=pd.concat([read(f/'inner_scores.csv.gz') for f in folds],ignore_index=True)
    coeff=export('LR_COEFFICIENTS',pd.concat([read(f/'lr_hba1c_coefficients.csv') for f in folds],ignore_index=True))
    assert len(cfg)==50*20 and cfg.groupby('model').size().eq(50).all()
    oof=allp[allp.partition=='test'].drop(columns='partition').copy()
    assert not oof.duplicated(['model','Patient_ID','repetition']).any() and oof.groupby(['model','Patient_ID']).size().eq(10).all()
    train=(allp[allp.partition=='train'].groupby(['model','repetition','Patient_ID','outcome'],as_index=False).probability.mean())
    frame=read(RUN/'02_data/model_data.csv').set_index('Patient_ID')
    ids=frame.index;y=frame.outcome.to_numpy(int);h=frame.HbA1c.to_numpy()
    avg=oof.groupby(['model','Patient_ID','outcome'],as_index=False).probability.mean()
    bg=np.load(SRC/'paired_bootstrap.npz',allow_pickle=False)
    assert list(bg['participant_ids'])==list(ids)
    ip,ineg=bg['pos_idx'],bg['neg_idx'];n=len(y);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    weights=np.array([np.bincount(np.r_[p,q],minlength=n) for p,q in zip(ip,ineg)],float)
    assert ip.shape==(5000,len(pos)) and ineg.shape==(5000,len(neg)) and np.all(y[ip]==1) and np.all(y[ineg]==0)
    wp,wn=weights[:,pos],weights[:,neg]
    raw=placement(y,h);raw_draw=auc_draws(raw,wp,wn)
    rawlo,rawhi=ci(raw_draw);ase=delong_se(raw);a=raw.mean()
    marker=read(SRC/'hba1c_marker.csv').iloc[0]
    np.testing.assert_allclose([a,rawlo,rawhi],[marker.auc,marker.auc_low,marker.auc_high],atol=1e-13,rtol=0)
    export('RAW_HBA1C_SUMMARY',[dict(model=RAW,n=n,events=y.sum(),raw_auc=a,bootstrap_low=rawlo,bootstrap_high=rawhi,delong_low=max(0,a-norm.ppf(.975)*ase),delong_high=min(1,a+norm.ppf(.975)*ase),delong_se=ase,archived_auc=marker.auc,unit='%',positive_direction='higher measured HbA1c')])
    rep_rows=[]
    for (m,r),t in oof.groupby(['model','repetition'],sort=False):
        g=train[(train.model==m)&(train.repetition==r)]
        yy=t.outcome.to_numpy(int);p=t.probability.to_numpy()
        mt=metrics(yy,p);ta=measures(g.outcome.to_numpy(),g.probability.to_numpy())[0]
        rep_rows.append(dict(model=m,repetition=r,n=len(t),**mt,training_auc=ta,training_minus_oof=ta-mt['auc']))
    reps=export('REPEATED_CV_PERFORMANCE',rep_rows)
    labels=cfg.drop_duplicates('model').set_index('model')
    master0=read(SRC/'master.csv');archoof=read(SRC/'oof_mean.csv.gz')
    pred={RAW:h};u={RAW:raw};bd={RAW:raw_draw};brier={};loss={};net={};met={}
    summary=[];roc=[];cal=[];dca=[];thresholds=np.round(np.arange(.05,.801,.01),2)
    quant_thresholds=thresholds/(1-thresholds)
    def roc_values(m,s):
        fx,tx,rr=roc_curve(y,s,drop_intermediate=False);rows=[]
        for f,t,r in zip(fx,tx,rr):
            rows.append(dict(model=m,threshold_value=r if np.isfinite(r) else None,threshold_rule='score >= threshold' if np.isfinite(r) else 'above observed maximum',sensitivity=t,specificity=1-f,fpr=f,tpr=t,tp=round(t*len(pos)),fp=round(f*len(neg)),tn=round((1-f)*len(neg)),fn=round((1-t)*len(pos))))
        return rows
    rawroc=export('RAW_HBA1C_ROC',roc_values(RAW,h));roc+=rawroc.to_dict('records')
    for m,g in avg.groupby('model',sort=False):
        g=g.set_index('Patient_ID').loc[ids];np.testing.assert_array_equal(g.outcome,y)
        p=g.probability.to_numpy();assert np.isfinite(p).all() and min(p)>=0 and max(p)<=1
        lab=labels.loc[m];alg=lab.algorithm;s=lab.input_strategy;obj='auc' if lab.objective=='AUC_OPT' else 'logloss'
        U=placement(y,p);pred[m]=p;u[m]=U;bd[m]=auc_draws(U,wp,wn)
        brier[m]=weights@(p-y)**2/n;loss[m]=weights@logloss_individual(y,p)/n
        if (alg,s,obj) in archives():
            base=archoof[(archoof.algorithm==alg)&(archoof.strategy==NAMES[s])&(archoof.objective==obj)].set_index('patient_id').loc[ids]
            np.testing.assert_allclose(base.p,p,rtol=0,atol=1e-14)
            ref=master0[(master0.algorithm==alg)&(master0.strategy==NAMES[s])&(master0.objective==obj)].iloc[0]
            np.testing.assert_allclose([U.mean(),np.mean((p-y)**2)],[ref.auc,ref.brier],rtol=0,atol=1e-12)
            np.testing.assert_allclose(bd[m],bg['__'.join((alg,NAMES[s],obj))],rtol=0,atol=1e-12)
        mt=metrics(y,p);met[m]=mt;binary=p>=.5
        repeat=spread(reps.loc[reps.model==m,'auc']);fold_vals=cfg[cfg.model==m]
        low,high=ci(bd[m]);bl,bh=ci(brier[m]);ll,lh=ci(loss[m])
        summary.append(dict(model=m,role=lab.role,algorithm=alg,input_strategy=s,objective=lab.objective,n=n,events=len(pos),auc=mt.pop('auc'),auc_low=low,auc_high=high,**{'repeat_'+k:v for k,v in repeat.items()},**mt,brier_low=bl,brier_high=bh,logloss_low=ll,logloss_high=lh,threshold=.5,tp=int(sum(binary&(y==1))),tn=int(sum(~binary&(y==0))),fp=int(sum(binary&(y==0))),fn=int(sum(~binary&(y==1))),mean_train_auc=fold_vals.train_auc.mean(),mean_test_auc=fold_vals.test_auc.mean(),mean_train_test_gap=fold_vals.train_test_auc_gap.mean()))
        roc+=roc_values(m,p)
        bins=np.searchsorted(np.unique(np.quantile(p,np.linspace(0,1,6)))[1:-1],p)
        for i in np.unique(bins):
            z=bins==i;cal.append(dict(model=m,bin=i+1,n=z.sum(),events=y[z].sum(),mean_predicted=p[z].mean(),observed_fraction=y[z].mean(),minimum=p[z].min(),maximum=p[z].max()))
        binarygrid=p[:,None]>=thresholds
        utility=binarygrid*(y[:,None]-(1-y[:,None])*quant_thresholds)
        estimates=utility.mean(axis=0);net[m]=(estimates,weights@utility/n)
        nlo,nhi=ci(net[m][1])
        for j,t in enumerate(thresholds):
            dca.append(dict(model=m,threshold=t,net_benefit=estimates[j],ci_low=nlo[j],ci_high=nhi[j],treat_all=y.mean()-(1-y.mean())*quant_thresholds[j],treat_none=0.))
    perf=export('MODEL_PERFORMANCE',summary).set_index('model')
    export('BRIER_LOGLOSS',perf.reset_index()[['model','role','brier','brier_low','brier_high','logloss','logloss_low','logloss_high']])
    export('CALIBRATION',cal);export('DCA',dca);export('ROC',roc)
    export('MODEL_CONFIGURATIONS',cfg[['model','role','algorithm','input_strategy','objective','outer_id','repetition','fold','features','input_count','parameter_index','hyperparameters','inner_mean_auc','inner_mean_logloss','selector','fit_source','estimator']])
    export('OUTER_FOLD_PERFORMANCE',cfg[['model','repetition','fold','outer_id']+[c for c in cfg if c.startswith(('train_','test_'))]])
    export('PARAMETER_FREQUENCY',cfg.groupby(['model','parameter_index','hyperparameters'],as_index=False).size().rename(columns={'size':'outer_folds'}))
    save(scores,RECORDS/'INNER_GRID_SCORES.csv.gz')
    export('PARAMETER_GRID',[dict(algorithm=alg,parameter_index=i,parameters=json.dumps(c,sort_keys=True)) for alg,grid in GRID.items() for i,c in enumerate(grid)])
    save(oof,RECORDS/'OOF_LONG.csv.gz')
    def wide(df,idx):
        return df.pivot(index=idx,columns='model',values='probability').reset_index().rename_axis(None,axis=1)
    export('OOF_PREDICTIONS',wide(oof,['repetition','fold','outer_id','Patient_ID','outcome']))
    export('PARTICIPANT_MEAN_OOF',wide(avg,['Patient_ID','outcome']).merge(frame.HbA1c,on='Patient_ID',validate='one_to_one'))
    historical=read(SRC/'paired.csv').query("family=='HbA1c clinical reference'").copy()
    hlookup={(key(r.algorithm,CODES[r.model]),key(r.reference_algorithm,CODES[r.reference])):r for r in historical.itertuples()}
    pairs=[];boot=[];dcc=[]
    for ident,question,family,a,b,target in compare_pairs(NAMES,historical):
        U=u[a]-u[b];d=U.mean();se=delong_se(U);p=2*norm.sf(abs(d)/se) if se>0 else float(d==0)
        lo,hi=ci(bd[a]-bd[b]);row=dict(comparison_id=ident,question=question,holm_family=family,model_A=a,model_B=b,hypothesis=target,auc_A=u[a].mean(),auc_B=u[b].mean(),delta_auc=d,auc_ci_low=lo,auc_ci_high=hi,delong_se=se,raw_p=p)
        if b!=RAW:
            for col,arr in [('brier',brier),('logloss',loss)]:
                l,r=ci(arr[a]-arr[b]);row.update({col+'_A':perf.loc[a,col],col+'_B':perf.loc[b,col],'delta_'+col:perf.loc[a,col]-perf.loc[b,col],col+'_ci_low':l,col+'_ci_high':r})
            for col in ['calibration_intercept','calibration_slope']:
                row[col+'_A']=perf.loc[a,col];row[col+'_B']=perf.loc[b,col];row['delta_'+col]=row[col+'_A']-row[col+'_B']
            if question in ('C','D'):
                step=net[a][0]-net[b][0];dl,dh=ci(net[a][1]-net[b][1])
                for j,th in enumerate(thresholds):dcc.append(dict(comparison_id=ident,model_A=a,model_B=b,threshold=th,net_benefit_A=net[a][0][j],net_benefit_B=net[b][0][j],delta_net_benefit=step[j],ci_low=dl[j],ci_high=dh[j]))
        old=hlookup.get((a,b))
        if old:
            np.testing.assert_allclose([d,lo,hi,p,row['delta_brier']],[old.delta_auc,old.ci_low,old.ci_high,old.raw_p,old.delta_brier],rtol=0,atol=1e-12)
            row.update(historical_raw_p=old.raw_p,historical_holm_6=old.holm_p)
        pairs.append(row)
        for metric in ['auc','brier','logloss']:
            if 'delta_'+metric not in row:continue
            boot.append(dict(comparison_id=ident,model_A=a,model_B=b,metric=metric,difference=row['delta_'+metric],ci_low=row[metric+'_ci_low'],ci_high=row[metric+'_ci_high'],paired_bootstrap=5000,seed=20261128))
    pair=pd.DataFrame(pairs);pair['family_size']=pair.groupby('holm_family').raw_p.transform('size');pair['holm_p']=pair.groupby('holm_family').raw_p.transform(holm);pair['holm_significant']=pair.holm_p<.05
    assert sorted(pair.family_size.unique())==[2,9] and pair.historical_holm_6.notna().sum()==6
    export('PAIRWISE_DELONG',pair);export('PAIRED_BOOTSTRAP',boot);export('DCA_INCREMENT',dcc)
    export('MULTIPLE_TESTING',pair[['holm_family','family_size','comparison_id','question','hypothesis','model_A','model_B','raw_p','holm_p','holm_significant','historical_raw_p','historical_holm_6','delta_auc','auc_ci_low','auc_ci_high','delta_brier','brier_ci_low','brier_ci_high']])
    # Which positive–negative pairs change rank after cross-fitted logistic mapping?
    ul=u[key('LR','HBA1C')];rawu=u[RAW];ties=rawu==.5
    rrows=[]
    for desc,mask in [('Same measured HbA1c',ties),('Different measured HbA1c',~ties),('All outcome-discordant pairs',np.ones_like(ties,bool))]:
        a=rawu[mask];l=ul[mask]
        rrows.append(dict(pair_group=desc,n_pairs=mask.sum(),raw_concordance=a.sum(),lr_oof_concordance=l.sum(),pairs_gained=int(sum(l>a)),pairs_lost=int(sum(l<a)),pairs_unchanged=int(sum(l==a)),net_concordance=np.sum(l-a),contribution_to_delta_auc=(l-a).sum()/rawu.size))
    export('RAW_LR_RANK_AUDIT',rrows)
    physical=len(list(FOLDS.glob('*/*.joblib')))
    print(f'{len(perf)} model objectives; {len(oof)} held-out predictions; {physical} new outer fits. All historical paired results matched.',flush=True)
    print(pair[['comparison_id','delta_auc','auc_ci_low','auc_ci_high','raw_p','holm_p','delta_brier']].round(4).to_string(index=False))
if __name__=='__main__':main()
