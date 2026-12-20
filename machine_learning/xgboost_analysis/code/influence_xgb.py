"""Nested QRC sensitivity after the caller's prespecified participant exclusion."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'program'))
from influence_prepare import reduced_partition, trim_split
from augment_fit import (QC, FULL, CLIN, GRID, foldname, read_json, write_json, root_data, tags,
                         fit_q_baselines, quantitative_inputs, domain_options, radiomics_families,
                         select_groups, InnerPartition, SelectionScores, fit_external, joblib)
from screening import domain_lasso, filter_domain, lasso, StratifiedKFold
from statistics_rf import measures
from concurrent.futures import ProcessPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np

OUT = HERE.parent/'influence'
def q_children(data, ix, q):
    part = data.iloc[ix]
    x = part[q].to_numpy(float)
    y = part.outcome.to_numpy(int)
    def fitted(indices):
        keep, _ = filter_domain(x[indices], q)
        return keep, lasso(part[keep].to_numpy(float)[indices], y[indices], keep)
    kept, coef = fitted(np.arange(len(y)))
    bank = dict(correlation={'Q':{'retained':kept}}, lasso={'Q':coef}, subfolds=[])
    for child, _ in StratifiedKFold(5, shuffle=True, random_state=42).split(x,y):
        bank['subfolds'].append({'Q':{'lasso':fitted(child)[1]}})
    return {(QC,*rule):names+tuple(CLIN) for rule,names in domain_lasso(bank,'Q').items()}

def reselect(i, data, fields, original, split, removed, dest):
    fold = foldname(i)
    source = ROOT/'07_influence_refit'/fold
    frozen = ROOT/'03_quantitative_baselines'/fold
    entries = tags(original)
    raw = [read_json(source/('selection_'+tag+'.json.gz') if removed in tr else
                     ROOT/'03_selection'/fold/(tag+'.json.gz')) for tag,tr,_ in entries]
    q_banks = [quantitative_inputs(b,(QC,)) for b in raw]
    anchors = []
    for j,(tag,old_train,_) in enumerate(entries):
        saved = read_json(frozen/(tag+'.json.gz'))
        children = split['inner'] if j==0 else [trim_split(s,removed) for s in saved['internal_folds']]
        changed = removed in old_train
        if changed:
            banks = q_banks[1:] if j==0 else [q_children(data,c['train'],fields['Q']) for c in children]
            anchor = fit_q_baselines(data,{'features':fields['Q']+CLIN},children,banks,q_banks[j],
                                     algorithms=['XGB'],groups=(QC,),auc_only=True)['XGB']['auc'][QC]
        else:
            anchor = saved['models']['XGB']['auc'][QC]
        anchors.append(anchor)
        write_json(dest/('Q_'+tag+'.json.gz'),dict(choice=anchor,internal_folds=children,reselected=changed))
    panels = []
    for b,a in zip(raw,anchors):
        q = tuple(f for f in a['features'] if f not in CLIN)
        panels.append({('radiomics',FULL,'auc',*rule):q+r+tuple(CLIN)
                       for rule,r in domain_options(b,'R',True).items()})
    scores = SelectionScores([InnerPartition(data,fields,s,b,'XGB') for s,b in zip(split['inner'],panels[1:])])
    (rule,k), _ = select_groups(scores,radiomics_families(panels,FULL,'auc'),0,range(len(GRID['XGB'])),'auc')
    pd.DataFrame(scores.audit).to_csv(dest/'candidate_scores.csv.gz',index=False)
    fs = panels[0][rule]
    write_json(dest/'selected_inner_panels.json', [list(b[rule]) for b in panels[1:]])
    pa,pb,bundle = fit_external(data,split,fs,'XGB',k)
    joblib.dump(bundle,dest/'QRC.joblib',compress=3)
    return dict(rule=rule,parameter_index=k,features=fs,inner_auc=scores.all[rule,k][0],
                inner_logloss=scores.all[rule,k][1]),pa,pb

def fold_fit(i):
    folder=foldname(i)
    dest=OUT/folder
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'fits.json').exists():return folder
    data,fields,original,split,removed=reduced_partition(ROOT,i)
    directory=ROOT/'04_models'/folder/'XGB'/'v23'
    old=next(m for m in read_json(directory/'models.json') if m['strategy']==FULL)
    before=[]
    for tag,filename in [('train','train'),('test','oof')]:
        vals=pd.read_csv(directory/(filename+'.csv.gz'),float_precision='round_trip')
        before.append(vals.loc[vals.strategy.eq(FULL)].set_index('patient_id').loc[data.iloc[split[tag]].Patient_ID,'p'].to_numpy())
    changed=removed in original['train']
    with threadpool_limits(limits=1):
        if changed:cur,pa,pb=reselect(i,data,fields,original,split,removed,dest)
        else:cur,pa,pb=old,*before
    records=[];observations=[]
    for arm,model,probs in [('full_training',old,before),('removed_refit',cur,(pa,pb))]:
        scores={}
        for tag,prob in zip(('train','test'),probs):
            part=data.iloc[split[tag]]
            scores[tag]=measures(part.outcome.to_numpy(),prob)[0]
            observations.append(pd.DataFrame(dict(arm=arm,sample=tag,repetition=i//5+1,fold=i%5+1,
                       patient_id=part.Patient_ID,outcome=part.outcome,p=prob)))
        records.append(dict(arm=arm,rule=model['rule'],parameter_index=model['parameter_index'],features=model['features'],
                  train_auc=scores['train'],test_auc=scores['test'],gap=scores['train']-scores['test'],reselected=changed))
    pd.concat(observations).to_csv(dest/'predictions.csv.gz',index=False,float_format='%.17g')
    write_json(dest/'fits.json',records)
    return folder

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 10) as pool:
        for n,future in enumerate(as_completed([pool.submit(fold_fit,i) for i in range(50)]),1):
            print(n,'/ 50',future.result(),flush=True)
