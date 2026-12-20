"""Extend existing fold fits using saved nominations, inner scores and outer predictions."""
from revision_fit import *

def load_scores(directory,scores,banks):
    history=pd.read_csv(directory/'inner_candidate_scores.csv.gz',float_precision='round_trip')
    for row in history.itertuples():
        spec=tuple(json.loads(row.spec));k=row.classifier_index
        if spec not in banks[0] or any(spec not in b for b in banks[1:]):continue
        scores.all[spec,k]=(row.mean_inner_AUC,row.mean_inner_logloss,row.mean_inputs)
        for p,bank,a,l,n in zip(scores.parts,banks[1:],json.loads(row.fold_AUC),json.loads(row.fold_logloss),json.loads(row.fold_inputs)):
            p.cache[bank[spec],k]=(a,l,n)

def radiomics_families(banks,group,objective):
    prefix=('radiomics',group,objective)
    common=set.intersection(*(set(b) for b in banks))
    rules=[k for k in banks[0] if k[:3]==prefix and k in common]
    return {family:[k for k in rules if k[3]==family] for family in ['zero','lasso','global_oob',*R_FAMILIES]}

def extended_choices(scores,banks,alg):
    winners={};configs=range(len(GRID[alg]))
    if alg=='XGB':
        for group in R_GROUPS:
            rules=radiomics_families(banks,group,'auc')
            winners[group,'auc']=select_groups(scores,rules,0,configs,'auc')[0]
        spec=('fixed',HBC)
        keys=[(spec,k) for k in configs];scores.evaluate(keys,'XGB HbA1c clinical')
        winners[HBC,'auc']=scores.best(keys,'auc')
        full_rule=winners[FULL,'auc'][0];spec=('independent_HbA1c',*full_rule)
        for b in banks:b[spec]=b[full_rule]+(HBA,)
        keys=[(spec,k) for k in configs];scores.evaluate(keys,'XGB HbA1c fusion')
        winners[HBF,'auc']=scores.best(keys,'auc')
    else:
        for b in banks:
            for fs in panels()[2]:b[('nested_hba_pair',*fs)]=ordered(fs)+tuple(CLIN)+(HBA,)
        options={'double':[('nested_hba_pair',*fs) for fs in panels()[2]]}
        for obj in ['auc','logloss']:
            winners[HBN,obj]=select_groups(scores,options,0,configs,obj)[0]
        for group in (RC,FULL):
            options=radiomics_families(banks,group,'auc')
            # Both ablation arms follow the exact requested pools; the main RF also allows an explicit empty proposal.
            for name,families in [(ablated(group),['lasso','global_oob']),(nominated(group),['lasso','global_oob',*R_FAMILIES])]:
                subset={f:options[f] for f in families}
                winners[name,'auc']=select_groups(scores,subset,0,configs,'auc')[0]
    return winners

def add_models(data,fields,split,directory,banks,scores,winners):
    dest=directory/'v23';dest.mkdir(exist_ok=True);alg=directory.name
    old=read_json(directory/'models.json')
    models={(tuple(r['features']),r['parameter_index']):r['model_id'] for r in old}
    existing={r['model_id']:(r['strategy'],r['objective']) for r in old}
    source={kind:pd.read_csv(directory/(kind+'.csv.gz'),float_precision='round_trip',dtype={'patient_id':str})
            .set_index(['strategy','objective','patient_id']).sort_index().p for kind in ['train','oof']}
    outputs={'train':[],'oof':[]};records=[];inner=[];cache={};new_count=0;y=data.outcome.to_numpy(int)
    for (name,obj),(rule,k) in winners.items():
        features=banks[0][rule];key=features,k
        if key not in cache:
            mid=models.get(key)
            if mid:
                scores_out=[source[kind].loc[existing[mid]].loc[data.iloc[split[tag]].Patient_ID].to_numpy() for kind,tag in [('train','train'),('oof','test')]]
            else:
                new_count+=1;mid=f'E{new_count:03d}'
                pa,pb,bundle=fit_external(data,split,features,alg,k);scores_out=[pa,pb]
                joblib.dump(bundle,directory/(mid+'.joblib'),compress=3)
            cache[key]=(mid,*scores_out)
        mid,pa,pb=cache[key];a,ll,_=scores.all[rule,k]
        route=rule[3] if rule[0]=='radiomics' else 'nested two with HbA1c' if name==HBN else 'independent fusion + HbA1c' if name==HBF else 'prespecified inputs'
        train_auc=measures(y[split['train']],pa)[0];test_auc=measures(y[split['test']],pb)[0]
        records.append(dict(strategy=name,objective=obj,chosen_route=route,rule=rule,model_id=mid,parameter_index=k,parameters=GRID[alg][k],
             features=features,nQ=sum(f in fields['Q'] for f in features),nR=sum(f in fields['R'] for f in features),n_total=len(features),
             inner_auc=a,inner_logloss=ll,train_auc=train_auc,test_auc=test_auc,fold_gap=train_auc-test_auc))
        inner.append(dict(strategy=name,objective=obj,features=[b[rule] for b in banks[1:]]))
        for kind,tag,values in [('train','train',pa),('oof','test',pb)]:
            ids=split[tag]
            outputs[kind].append(pd.DataFrame(dict(strategy=name,objective=obj,patient_id=data.iloc[ids].Patient_ID.to_numpy(),outcome=y[ids],p=np.asarray(values,dtype=float))))
    for kind,frames in outputs.items():csv(pd.concat(frames),dest/(kind+'.csv.gz'))
    csv(scores.audit,dest/'new_inner_scores.csv.gz')
    write_json(dest/'models.json',records);snapshot(dest/'chosen_inner_inputs.json.gz',inner)
    write_json(dest/'complete.json',dict(strategies=len(records),new_outer_fits=new_count,reused_base_fits=sum(r['model_id'] in existing for r in records)))

def extend_fold(task):
    root,i=task;root=Path(root);fold=foldname(i);data,fields=root_data(root)
    split=read_json(root/'01_protocol/splits.json')['folds'][i]
    raw=[read_json(root/'03_selection'/fold/(tag+'.json.gz')) for tag,_,_ in tags(split)]
    anchors=[read_json(root/'03_quantitative_baselines'/fold/(tag+'.json.gz'))['models'] for tag,_,_ in tags(split)]
    with threadpool_limits(limits=1):
        for alg in ('RF','XGB'):
            directory=root/'04_models'/fold/alg
            if (directory/'v23/complete.json').is_file():continue
            banks=[candidates_for_partition(b,a,alg,'auc') for b,a in zip(raw,anchors)]
            scores=SelectionScores([InnerPartition(data,fields,s,b,alg) for s,b in zip(split['inner'],banks[1:])])
            load_scores(directory,scores,banks)
            winners=extended_choices(scores,banks,alg)
            add_models(data,fields,split,directory,banks,scores,winners)
    return i

if __name__=='__main__':
    root=Path(sys.argv[1]);parallel(root,int(sys.argv[2]),extend_fold,'XGBoost 独立选优、HbA1c 及提名消融',
        lambda i:all((root/'04_models'/foldname(i)/a/'v23/complete.json').is_file() for a in ('RF','XGB')))
