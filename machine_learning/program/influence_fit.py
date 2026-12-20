"""Refit the three requested RF procedures on the original folds after removing the prespecified participant."""
from recommend import choose, decision_table
from influence_prepare import reduced_partition
from revision_fit import *

TARGETS=(QC,FULL,COMPACT)

def candidate_sets(raw,anchor):
    base=quantitative_inputs(raw,(QC,))
    for name in [IMAT,SMFF,PAIR_C,TRIPLE]:
        base['fixed',name]=ordered(f for f in FIXED_INPUTS[name] if f not in CLIN)+tuple(CLIN)
    for group in panels().values():
        for pair in group:base[('panel',*pair)]=ordered(pair)+tuple(CLIN)
    q=tuple(f for f in anchor['features'] if f not in CLIN)
    for rule,features in domain_options(raw,'R',True).items():
        base[('radiomics',*rule)]=q+features+tuple(CLIN)
    return base

def select_models(root,i,data,fields,split,original,case):
    fold=foldname(i);directory=root/'07_influence_refit'/fold
    banks=[];anchors=[]
    for tag,old_train,_ in tags(original):
        prefix=directory/('selection_'+tag+'.json.gz') if case in old_train else root/'03_selection'/fold/(tag+'.json.gz')
        raw=read_json(prefix);anchor=read_json(directory/('quantitative_'+tag+'.json.gz'))['model']
        banks.append(candidate_sets(raw,anchor));anchors.append(anchor)
    scores=SelectionScores([InnerPartition(data,fields,s,b,'RF') for s,b in zip(split['inner'],banks[1:])])
    grid=range(len(RF_GRID))
    best={QC:(tuple(anchors[0]['rule']),anchors[0]['parameter'])}
    common=set.intersection(*(set(b) for b in banks))
    opts={fam:[r for r in banks[0] if r in common and r[:2]==('radiomics',fam)] for fam in ['zero','lasso','global_oob',*R_FAMILIES]}
    best[FULL]=select_groups(scores,opts,0,grid,'auc')[0]
    for name in [IMAT,SMFF,PAIR_C,TRIPLE]:
        spec=('fixed',name);keys=[(spec,k) for k in grid];scores.evaluate(keys,'fixed phenotype')
        best[name]=scores.best(keys,'auc')
    for size,name in [(1,N1),(2,N2),(3,N3)]:
        best[name]=select_groups(scores,{'phenotypes':[('panel',*p) for p in panels()[size]]},0,grid,'auc')[0]
    inputs={name:[b[rule] for b in banks[1:]] for name,(rule,k) in best.items()}
    lookup={name:dict(parameter_index=k,inner_auc=scores.all[rule,k][0],inner_logloss=scores.all[rule,k][1])
            for name,(rule,k) in best.items() if name in COMPACT_INPUTS}
    table=decision_table(data,fields,split,lookup,inputs,COMPACT_INPUTS)
    pick=choose(COMPACT_INPUTS,table);csv(table.reset_index(),directory/'compact_inner_choice.csv')
    csv(scores.audit,directory/'inner_scores.csv.gz')
    write_json(directory/'inner_inputs.json.gz',inputs)
    return {name:(best[route],banks[0][best[route][0]],route) for name,route in [(QC,QC),(FULL,FULL),(COMPACT,pick)]}

def assess(folder,data,split,strategies):
    ys=data.outcome.to_numpy(int);records=[];observations=[];cache={}
    for name,((rule,k),features,selected) in strategies.items():
        key=(tuple(features),k)
        if key not in cache:
            pa,pb,bundle=fit_external(data,split,features,'RF',k);label=f'RF{len(cache)+1:02d}'
            joblib.dump(bundle,folder/(label+'.joblib'),compress=3);cache[key]=pa,pb,label
        pa,pb,label=cache[key];a=measures(ys[split['train']],pa)[0];b=measures(ys[split['test']],pb)[0]
        records.append(dict(strategy=name,features=features,selected_strategy=selected,rule=rule,parameter_index=k,
                            model_id=label,train_auc=a,test_auc=b,fold_gap=a-b,training_changed=True))
        for tag,prob in [('train',pa),('test',pb)]:
            ix=split[tag];observations.append(pd.DataFrame(dict(strategy=name,sample=tag,patient_id=data.iloc[ix].Patient_ID.to_numpy(),outcome=ys[ix],p=prob)))
    return records,pd.concat(observations,ignore_index=True)

def original_records(root,i,data,split):
    fold=foldname(i);parent=root/'04_models'/fold;folder=parent/'RF'
    lookup={r['strategy']:r for r in read_json(folder/'models.json') if r['objective']=='auc'}
    chosen=read_json(parent/'inner_decision.json')[COMPACT]
    preds={tag:pd.read_csv(folder/(f+'.csv.gz'),float_precision='round_trip',dtype={'patient_id':str}).query("objective=='auc'") for tag,f in [('train','train'),('test','oof')]}
    records=[];observations=[]
    for name in TARGETS:
        src=chosen if name==COMPACT else name
        r=lookup[src];auc={}
        for tag in ['train','test']:
            ix=split[tag];rows=preds[tag];v=rows[rows.strategy==src].set_index('patient_id').loc[data.iloc[ix].Patient_ID].reset_index()
            auc[tag]=measures(v.outcome.to_numpy(),v.p.to_numpy())[0]
            observations.append(v[['patient_id','outcome','p']].assign(strategy=name,sample=tag))
        records.append(dict(strategy=name,features=r['features'],selected_strategy=src,rule=r['rule'],parameter_index=r['parameter_index'],
            model_id=str(Path('04_models')/fold/'RF'/r['model_id']),train_auc=auc['train'],test_auc=auc['test'],fold_gap=auc['train']-auc['test'],training_changed=False))
    return records,pd.concat(observations,ignore_index=True)

def refit(task):
    root,i=task;root=Path(root);fold=foldname(i);directory=root/'07_influence_refit'/fold
    data,fields,original,split,case=reduced_partition(root,i)
    old,before=original_records(root,i,data,split)
    with threadpool_limits(limits=1):
        if case in original['train']:
            choices=select_models(root,i,data,fields,split,original,case)
            new,after=assess(directory,data,split,choices)
        else:
            new,after=old,before
    write_json(directory/'fits.json',dict(full_training=old,removed_refit=new))
    csv(pd.concat([before.assign(analysis='full_training'),after.assign(analysis='removed_refit')],ignore_index=True),directory/'probabilities.csv.gz')
    write_json(directory/'complete.json',dict(refit=case in original['train'],test_subjects=len(split['test'])))
    return i

def run(root,workers):
    root=Path(root);out=root/'07_influence_refit'
    if read_json(out/'status.json')['applicable']:
        parallel(root,workers,refit,'三种 RF 的高影响个体重拟合',lambda i:(out/foldname(i)/'complete.json').is_file())

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
