from protocol import *
from fold_outputs import fold_records
from selection import parallel,auc_fast
import joblib
from collections import defaultdict

def explain_model(bundle,raw,y,ids,fold_index):
    import shap
    names=bundle['features']
    if not names:
        p=float(bundle['training_prevalence'])
        rows=[dict(patient_id=k,feature='__baseline__',raw_value=0.,shap=0.,expected_probability=p,predicted_probability=p) for k in ids]
        return rows,[],0.
    z=bundle['imputer'].transform(raw[names].to_numpy(float)).astype(np.float32)
    forest=bundle['model'];p=forest.predict_proba(z)[:,1]
    # Path-dependent TreeSHAP uses training-tree path counts; raw output of a sklearn RF
    # is its probability. No outer test features or outcomes enter the reference.
    explainer=shap.TreeExplainer(forest,feature_perturbation='tree_path_dependent',model_output='raw')
    original=explainer.model.thresholds
    t=original.astype(np.float32);up=t.astype('d')>original
    t[up]=np.nextafter(t[up],np.float32(-np.inf));explainer.model.thresholds=t.astype('d')
    phi=explainer.shap_values(z,check_additivity=True)[:,:,1]
    base=float(explainer.expected_value[1])
    residual=float(np.max(np.abs(base+phi.sum(axis=1)-p)))
    if residual>1e-5:raise ArithmeticError(f'TreeSHAP reconstruction error {residual:.4g}')
    shaprows=[]
    for j,f in enumerate(names):
        shaprows.extend(dict(patient_id=id_,feature=f,raw_value=float(val),shap=float(v),expected_probability=base,
                     predicted_probability=float(pr)) for id_,val,v,pr in zip(ids,raw[f],phi[:,j],p))
    baseline=auc_fast(y,p);perms=[]
    rng=np.random.default_rng(8100+fold_index);orders=[rng.permutation(len(y)) for _ in range(10)]
    for j,f in enumerate(names):
        block=np.tile(z,(len(orders),1,1))
        for k,order in enumerate(orders):block[k,:,j]=z[order,j]
        pred=forest.predict_proba(block.reshape(-1,len(names)))[:,1].reshape(len(orders),len(y))
        drops=[float(baseline-auc_fast(y,a)) for a in pred]
        perms.append(dict(feature=f,mean_auc_drop=float(np.mean(drops)),all_10=drops,mean_abs_shap=float(np.abs(phi[:,j]).mean()),
                          mean_signed_shap=float(phi[:,j].mean())))
    return shaprows,perms,residual

def explain_fold(task):
    root,oi=task;root=Path(root);out=root/'05_explanation'/foldname(oi);out.mkdir(parents=True,exist_ok=True)
    if (out/'v23_complete.json').exists():return oi
    frame,_=root_data(root);idx=read_json(root/'01_protocol/splits.json')['folds'][oi]['test']
    test=frame.iloc[idx];p=root/'04_models'/foldname(oi)/'RF'
    rec=fold_records(p)
    groups=defaultdict(list)
    for row in rec:groups[row['model_id']].append([row['strategy'],row['objective']])
    prior=read_json(out/'complete.json') if (out/'complete.json').exists() else {}
    existing=set(prior.get('model_map',{}))
    all_phi=[];all_imp=[];maxerr=prior.get('max_additivity_error',0)
    if existing:
        old_phi=pd.read_csv(out/'participant_shap.csv.gz',float_precision='round_trip',dtype={'patient_id':str})
        all_imp=read_json(out/'importance.json')
    for mid,aliases in groups.items():
        if mid in existing:continue
        bundle=joblib.load(p/(mid+'.joblib'))
        rows,imp,err=explain_model(bundle,test,test.outcome.to_numpy(),test.Patient_ID.tolist(),oi)
        maxerr=max(maxerr,err)
        all_phi.extend(dict(model_id=mid,**r) for r in rows)
        all_imp.extend(dict(model_id=mid,**r) for r in imp)
    phi=pd.DataFrame(all_phi)
    if existing:phi=pd.concat([old_phi,phi],ignore_index=True)
    csv(phi,out/'participant_shap.csv.gz')
    write_json(out/'importance.json',all_imp)
    write_json(out/'complete.json',dict(model_map=groups,max_additivity_error=maxerr))
    write_json(out/'v23_complete.json',dict(models=len(groups)))
    return oi
if __name__=='__main__':
    root=Path(sys.argv[1]);(root/'05_explanation').mkdir(exist_ok=True)
    parallel(root,int(sys.argv[2]),explain_fold,'解释',lambda i:(root/'05_explanation'/foldname(i)/'v23_complete.json').exists())
