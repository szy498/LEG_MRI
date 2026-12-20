"""Generate candidate inputs from a single fitting partition and select quantitative baselines."""
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from revision_design import *
from models import SelectionScores, InnerPartition
from selection import filter_domain, lasso, rank_domain, parallel, threadpool_limits

def ordered(features):
    return tuple(sorted(features,key=priority))

def domain_lasso(bank,domain):
    kept=bank['correlation'][domain]['retained']
    options={}
    for c in CS:
        key=str(c)
        votes=Counter(f for child in bank['subfolds'] for f in child[domain]['lasso'][key])
        options['lasso',c,0]=ordered(bank['lasso'][domain][key])
        for minimum in (4,5):
            options['lasso',c,minimum]=ordered(f for f in kept if votes[f]>=minimum)
    return options

def domain_options(bank,domain,clinical):
    ranking=bank['oob' if clinical else 'oob_image'][domain]['ranking']
    options={('zero',):()} if domain=='R' else {}
    options.update(domain_lasso(bank,domain))
    for size in KS:
        options['global_oob',size]=ordered(ranking[:size])
    if domain=='R':
        for fam in R_FAMILIES:
            members=[f for f in ranking if family(f)==fam]
            if len(members)>=2:
                options[fam,'top2']=ordered(members[:2])
    return options

def quantitative_inputs(bank,groups=(Q,QC)):
    result={}
    for group in groups:
        clinical=group==QC
        suffix=tuple(CLIN) if clinical else ()
        for rule,names in domain_options(bank,'Q',clinical).items():
            result[(group,*rule)]=names+suffix
    return result

def select_groups(scores,groups,pilot,configs,objective):
    options=[r for rows in groups.values() for r in rows]
    scores.evaluate([(r,pilot) for r in options],'candidate_screen')
    finalists={family:scores.best([(r,pilot) for r in rules],objective)[0]
               for family,rules in groups.items() if rules}
    keys=[(r,k) for r in finalists.values() for k in configs]
    scores.evaluate(keys,'classifier_refinement')
    winner=scores.best(keys,objective)
    by_family={fam:scores.best([(r,k) for k in configs],objective) for fam,r in finalists.items()}
    return winner,by_family

def fit_q_baselines(data,fields,splits,inner_banks,outer_bank,algorithms=GRID,groups=(Q,QC),auc_only=False):
    result={}
    for alg in algorithms:
        scores=SelectionScores([InnerPartition(data,fields,split,bank,alg) for split,bank in zip(splits,inner_banks)])
        for objective in (['auc','logloss'] if alg=='RF' and not auc_only else ['auc']):
            for group in groups:
                families=['lasso','global_oob'] if alg=='RF' else ['lasso']
                candidates={fam:[r for r in outer_bank if r[:2]==(group,fam)] for fam in families}
                (rule,k),routes=select_groups(scores,candidates,{'RF':0,'LR':4,'XGB':0}[alg],range(len(GRID[alg])),objective)
                entry=dict(rule=rule,parameter=k,features=outer_bank[rule],inner=scores.all[rule,k])
                entry['routes']={fam:dict(rule=r,parameter=h,features=outer_bank[r],inner=scores.all[r,h]) for fam,(r,h) in routes.items()}
                result.setdefault(alg,{}).setdefault(objective,{})[group]=entry
    return result

def quantitative_child_bank(data,indices,qnames,groups=(Q,QC)):
    part=data.iloc[indices];y=part.outcome.to_numpy(int);x=part[qnames].to_numpy(float)
    names,_=filter_domain(x,qnames)
    bank={'correlation':{'Q':{'retained':names}},'lasso':{'Q':lasso(part[names].to_numpy(float),y,names)},'subfolds':[]}
    for tr,_ in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
        retained,_=filter_domain(x[tr],qnames)
        coefficients=lasso(part[retained].to_numpy(float)[tr],y[tr],retained)
        bank['subfolds'].append({'Q':{'lasso':coefficients}})
    for group in groups:
        key,extra=('oob',CLIN) if group==QC else ('oob_image',[])
        inputs=names+extra
        bank[key]={'Q':rank_domain(part[inputs].to_numpy(float),y,inputs,names)}
    return quantitative_inputs(bank,groups)

def snapshot(path,payload):
    tmp=path.with_name(path.name.replace('.json.gz','.partial.json.gz'))
    write_json(tmp,payload);tmp.replace(path)

def tags(split):
    return [('outer',split['train'],split['test'])]+[(f'inner{j:02d}',s['train'],s['valid']) for j,s in enumerate(split['inner'],1)]

def anchor_fold(task):
    root,i=task;root=Path(root);frame,fields=root_data(root)
    split=read_json(root/'01_protocol/splits.json')['folds'][i]
    anchor_cv=read_json(root/'01_protocol/search.json')['anchor_inner']
    folder=root/'03_quantitative_baselines'/foldname(i);folder.mkdir(parents=True,exist_ok=True)
    partitions=tags(split);local={'features':fields['Q']+CLIN}
    banks=[quantitative_inputs(read_json(root/'03_selection'/foldname(i)/(tag+'.json.gz'))) for tag,tr,va in partitions]
    y=frame.outcome.to_numpy(int)
    with threadpool_limits(limits=1):
        for j,(tag,train,valid) in enumerate(partitions):
            target=folder/(tag+'.json.gz')
            if target.exists():continue
            if j==0:
                children=split['inner'];subsets=banks[1:]
            else:
                children=[{'train':tr,'valid':va} for tr,va in validation_partitions(train,y,anchor_cv)]
                subsets=[quantitative_child_bank(frame,sub['train'],fields['Q']) for sub in children]
            chosen=fit_q_baselines(frame,local,children,subsets,banks[j])
            snapshot(target,dict(train_ids=frame.iloc[train].Patient_ID.tolist(),valid_ids=frame.iloc[valid].Patient_ID.tolist(),
                internal_folds=[dict(train=child['train'],valid=child['valid']) for child in children],models=chosen))
    return i

if __name__=='__main__':
    root=Path(sys.argv[1])
    (root/'03_quantitative_baselines').mkdir(exist_ok=True)
    parallel(root,int(sys.argv[2]),anchor_fold,'逐分区固定定量基准',lambda i:all(
        (root/'03_quantitative_baselines'/foldname(i)/(t+'.json.gz')).is_file() for t in ['outer',*[f'inner{j:02d}' for j in range(1,11)]]))
