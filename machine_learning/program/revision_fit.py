"""Fit the seven current inputs and the prespecified phenotype and HbA1c comparisons."""
from screening import *
from selection import median_matrix
from models import model, measures
from sklearn.preprocessing import StandardScaler
import joblib

def candidates_for_partition(raw,anchor,alg,objective):
    bank=quantitative_inputs(raw)
    for name,features in FIXED_INPUTS.items():
        imaging=ordered(f for f in features if f not in CLIN+[HBA])
        bank['fixed',name]=imaging+tuple(f for f in CLIN+[HBA] if f in features)
    for size,combos in panels().items():
        for row in combos:bank[('panel',*row)]=ordered(row)+tuple(CLIN)
    for group in R_GROUPS:
        clinical=group in (RC,FULL)
        fixed_q=()
        if group in Q_BASE:
            names=anchor[alg][objective][Q_BASE[group]]['features']
            fixed_q=tuple(f for f in names if f not in CLIN)
        for rule,r in domain_options(raw,'R',clinical).items():
            bank[('radiomics',group,objective,*rule)]=fixed_q+r+(tuple(CLIN) if clinical else ())
    return bank

def fit_external(data,split,features,alg,config):
    tr,te=split['train'],split['test'];y=data.outcome.to_numpy(int)
    value=float(y[tr].mean())
    bundle=dict(features=list(features),training_prevalence=value,imputer=None,scaler=None,model=None)
    if not features:return np.full(len(tr),value),np.full(len(te),value),bundle
    x=data[list(features)].to_numpy(float)
    z,imp=median_matrix(x[tr]);v=imp.transform(x[te]);scaler=None
    if alg=='LR':
        scaler=StandardScaler().fit(z);z=scaler.transform(z);v=scaler.transform(v)
    estimator=model(alg,GRID[alg][config],y[tr]).fit(z,y[tr])
    bundle.update(imputer=imp,scaler=scaler,model=estimator)
    return estimator.predict_proba(z)[:,1],estimator.predict_proba(v)[:,1],bundle

def search_inputs(data,fields,split,alg,raw,anchors,transfers):
    objectives=['auc','logloss'] if alg=='RF' else ['auc']
    banks=[{} for _ in raw]
    for bank,source,anchor in zip(banks,raw,anchors):
        for objective in objectives:
            bank.update(candidates_for_partition(source,anchor,alg,objective))
    scores=SelectionScores([InnerPartition(data,fields,s,b,alg) for s,b in zip(split['inner'],banks[1:])])
    configs=range(len(GRID[alg]));pilot={'RF':0,'LR':4,'XGB':0}[alg]
    common=set.intersection(*(set(b) for b in banks))
    results={}
    def refine(rule,objective):
        keys=[(rule,k) for k in configs]
        scores.evaluate(keys,'classifier_refinement')
        return scores.best(keys,objective)
    for objective in objectives:
        best={};routes={}
        for name in FIXED_INPUTS:
            if alg!='RF' and name in [HBC,HBP]:continue
            best[name]=refine(('fixed',name),objective)
            routes[name]='prespecified inputs'
        for group in [Q,QC]:
            selected=anchors[0][alg][objective][group]
            spec,k=tuple(selected['rule']),selected['parameter']
            best[group]=spec,k;routes[group]=spec[1]
            scores.evaluate([(spec,k)],'quantitative baseline')
            if alg=='RF':
                for fam,sub in selected['routes'].items():
                    name=route_name(group,ROUTE_A if fam=='lasso' else ROUTE_B)
                    spec,k=tuple(sub['rule']),sub['parameter']
                    best[name]=spec,k;routes[name]=fam;scores.evaluate([(spec,k)],'quantitative comparison')
        if alg=='RF':
            for size,name in [(1,N1),(2,N2),(3,N3)]:
                group={'phenotypes':[('panel',*p) for p in panels()[size]]}
                best[name],_=select_groups(scores,group,pilot,configs,objective)
                routes[name]='training-partition quantitative phenotypes'
        for group in R_GROUPS:
            prefix=('radiomics',group,objective)
            if alg=='RF':
                rules=[r for r in banks[0] if r in common and r[:3]==prefix]
                families={family:[r for r in rules if r[3]==family] for family in ['zero','lasso','global_oob',*R_FAMILIES]}
                best[group],_=select_groups(scores,families,pilot,configs,objective)
            else:
                rule=prefix+tuple(transfers[group])
                best[group]=refine(rule,objective)
            spec=best[group][0];routes[group]=spec[3]
        if alg=='RF':
            for name,base in [(HBQ,QC),(HBF,FULL)]:
                base_rule=best[base][0];spec=('HbA1c',*base_rule)
                for bank in banks:bank[spec]=bank[base_rule]+(HBA,)
                best[name]=refine(spec,objective);routes[name]=routes[base]+' + HbA1c'
        results[objective]=best,routes
    return results,scores,banks

def fit_fold(task):
    root,i=task;root=Path(root);fold=foldname(i);data,fields=root_data(root)
    split=read_json(root/'01_protocol/splits.json')['folds'][i]
    inputs=tags(split)
    raw=[read_json(root/'03_selection'/fold/(tag+'.json.gz')) for tag,_,_ in inputs]
    anchors=[read_json(root/'03_quantitative_baselines'/fold/(tag+'.json.gz'))['models'] for tag,_,_ in inputs]
    parent=root/'04_models'/fold;parent.mkdir(parents=True,exist_ok=True)
    trace=[]
    for (tag,tr,va),bank in zip(inputs,raw):
        for clinical in [False,True]:
            opts=domain_options(bank,'R',clinical)
            trace.append(dict(partition=tag,clinical=clinical,train_ids=bank['train_ids'],valid_ids=data.iloc[va].Patient_ID.tolist(),
                              rules=[dict(rule=key,features=v) for key,v in opts.items()]))
    snapshot(parent/'radiomics_nominations.json.gz',trace)
    with threadpool_limits(limits=1):
        for alg in ['RF','LR','XGB']:
            folder=parent/alg;folder.mkdir(exist_ok=True)
            if not (folder/'complete.json').is_file():
                transfers={} if alg=='RF' else {r['strategy']:r['rule'][3:] for r in read_json(parent/'RF/models.json')
                             if r['strategy'] in R_GROUPS and r['objective']=='auc'}
                results,scores,banks=search_inputs(data,fields,split,alg,raw,anchors,transfers)
                csv(scores.audit,folder/'inner_candidate_scores.csv.gz')
                records=[];inner_inputs=[];pred=[];train=[];fitted={};y=data.outcome.to_numpy(int)
                for objective,(best,routes) in results.items():
                    for name,(spec,k) in best.items():
                        names=banks[0][spec];key=names,k
                        if key not in fitted:
                            label=f'M{len(fitted)+1:03d}'
                            pa,pb,bundle=fit_external(data,split,names,alg,k)
                            joblib.dump(bundle,folder/(label+'.joblib'),compress=3)
                            fitted[key]=label,pa,pb
                        label,pa,pb=fitted[key];ia,il,_=scores.all[spec,k]
                        ta=measures(y[split['train']],pa)[0];va=measures(y[split['test']],pb)[0]
                        records.append(dict(strategy=name,objective=objective,rule=spec,chosen_route=routes[name],model_id=label,
                            features=names,nQ=sum(f in fields['Q'] for f in names),nR=sum(f in fields['R'] for f in names),
                            n_total=len(names),parameters=GRID[alg][k],parameter_index=k,inner_auc=ia,inner_logloss=il,
                            train_auc=ta,test_auc=va,fold_gap=ta-va))
                        inner_inputs.append(dict(strategy=name,objective=objective,features=[b[spec] for b in banks[1:]]))
                        for output,indices,prob in [(train,split['train'],pa),(pred,split['test'],pb)]:
                            output.extend(dict(strategy=name,objective=objective,patient_id=data.Patient_ID.iloc[j],outcome=int(y[j]),p=float(v))
                                          for j,v in zip(indices,prob))
                csv(pred,folder/'oof.csv.gz');csv(train,folder/'train.csv.gz')
                write_json(folder/'models.json',records);snapshot(folder/'chosen_inner_inputs.json.gz',inner_inputs)
                write_json(folder/'complete.json',dict(models=len(records),unique_fits=len(fitted)))
    return i

if __name__=='__main__':
    root=Path(sys.argv[1])
    (root/'04_models').mkdir(exist_ok=True)
    parallel(root,int(sys.argv[2]),fit_fold,'七组输入、简约模型与 HbA1c',lambda i:all(
        (root/'04_models'/foldname(i)/alg/'complete.json').exists() for alg in GRID))
