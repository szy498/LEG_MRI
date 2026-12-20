from revision_design import *
from scipy.stats import rankdata,norm
from sklearn.metrics import roc_auc_score,brier_score_loss
from statsmodels.stats.multitest import multipletests
import joblib

def verify(root):
    root=Path(root);s=root/'06_statistics';frame,fields=root_data(root);by=frame.set_index('Patient_ID')
    m=pd.read_csv(s/'master.csv');pairs=pd.read_csv(s/'paired.csv');pt=pd.read_csv(s/'oof_mean.csv.gz',dtype={'patient_id':str},float_precision='round_trip')
    raw=pd.read_csv(s/'oof_detail.csv.gz',dtype={'patient_id':str},float_precision='round_trip')
    folds=pd.read_csv(s/'outer_models.csv.gz');ids=read_json(root/'01_protocol/splits.json')['participant_ids'];y=by.loc[ids].outcome.to_numpy()
    pos=np.where(y==1)[0];neg=np.where(y==0)[0];n1=len(pos);n0=len(neg)
    raw_boot=np.load(s/'paired_bootstrap.npz');scores={};aucs={}
    for r in m.itertuples():
        k=(r.algorithm,r.strategy,r.objective);g=pt[(pt.algorithm==k[0])&(pt.strategy==k[1])&(pt.objective==k[2])].set_index('patient_id').loc[ids]
        v=g.p.to_numpy();a=roc_auc_score(y,v);aucs[k]=a
        assert abs(a-r.auc)<1e-12 and abs(brier_score_loss(y,v)-r.brier)<1e-12
        boot=raw_boot['__'.join(k)]
        np.testing.assert_allclose(np.quantile(boot,[.025,.975]),[r.auc_low,r.auc_high],atol=1e-11)
        for j in [0,1999,4999]:
            ix=np.r_[raw_boot['pos_idx'][j],raw_boot['neg_idx'][j]]
            assert abs(roc_auc_score(y[ix],v[ix])-boot[j])<1e-12
        if k[2]=='auc':
            # Paired midrank calculation independently accounts for ties in both groups.
            z=rankdata(np.r_[v[pos],v[neg]])
            scores[k]=((z[:n1]-rankdata(v[pos]))/n0,1-(z[n1:]-rankdata(v[neg]))/n1)
    for fam,g in pairs.groupby('family'):
        np.testing.assert_allclose(multipletests(g.raw_p,method='holm')[1],g.holm_p,atol=1e-12)
    for r in pairs.itertuples():
        k=(r.algorithm,r.model,'auc');j=(r.reference_algorithm,r.reference,'auc')
        x,z=scores[k];t,w=scores[j];diff=aucs[k]-aucs[j]
        se=np.sqrt((x-t).var(ddof=1)/n1+(z-w).var(ddof=1)/n0)
        p=2*norm.sf(abs(diff)/se) if se>1e-14 else float(abs(diff)<1e-14)
        np.testing.assert_allclose([diff,se,p],[r.delta_auc,r.DeLong_SE,r.raw_p],atol=1e-12)
    manifest=read_json(root/'01_protocol/splits.json')['folds'];replayed=0
    for a in GRID:
        g=folds[(folds.algorithm==a)&(folds.objective=='auc')&folds.strategy.isin(CORE)]
        assert len(g)==350
        for r in g.itertuples():
            fs=json.loads(r.features)
            if r.strategy in [Q,R,QR]:assert not set(fs).intersection(CLIN+[HBA])
            if r.strategy in [C,QC,RC,FULL]:assert set(CLIN)<=set(fs) and HBA not in fs
            if r.strategy==C:assert fs==CLIN
            if r.repetition==1:
                path=root/'04_models'/foldname(r.fold-1)/a/(r.model_id+'.joblib')
                bundle=joblib.load(path);tr=frame.iloc[manifest[r.fold-1]['test']]
                if fs:
                    z=bundle['imputer'].transform(tr[fs].to_numpy(float))
                    if bundle['scaler'] is not None:z=bundle['scaler'].transform(z)
                    pred=bundle['model'].predict_proba(z)[:,1]
                else:pred=np.full(len(tr),bundle['training_prevalence'])
                saved=raw[(raw.algorithm==a)&(raw.strategy==r.strategy)&(raw.objective=='auc')&(raw.repetition==1)&(raw.fold==r.fold)].set_index('patient_id')
                np.testing.assert_allclose(pred,saved.loc[tr.Patient_ID,'p'],rtol=0,atol=1e-12);replayed+=1
    mt=pd.read_csv(s/'matrix_delta_auc.csv').set_index('row_minus_column').loc[CORE,CORE].to_numpy()
    np.testing.assert_allclose(mt,-mt.T,atol=1e-12);assert pairs.groupby('family').size().to_dict()=={k:len(v) for k,v in paired_families().items()}
    report=dict(participants=len(ids),prediction_series=len(m),outer_records=len(folds),OOF_predictions=len(raw),fold_replays=replayed,
              valid_paired_comparisons=len(pairs),core_matrix_pairs=21,bootstrap_n=5000)
    write_json(s/'analysis_reconciliation.json',report);print(report,flush=True)
if __name__=='__main__':verify(sys.argv[1])
