from common import *
import joblib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from models import InnerPartition, SelectionScores
from protocol import GRID
from revision_fit import fit_external
from fold_outputs import fold_records, probabilities
from forest import measures
from statistics_rf import metrics
from threadpoolctl import threadpool_limits

def core_performance(y,p):
    auc,loss=measures(y,p);binary=p>=.5
    return {'auc':auc,'logloss':loss,'brier':np.mean((y-p)**2),'accuracy':np.mean(binary==y),'sensitivity':np.mean(binary[y==1]),'specificity':np.mean(~binary[y==0])}

def fixed_scores(frame,split,alg):
    new_strategies=['HBA1C','C_HBA1C'] if alg=='LR' else ['HBA1C']
    bank={('fixed',NAMES[k]):tuple(INPUTS[k]) for k in new_strategies}
    field={'features':list(dict.fromkeys(f for v in bank.values() for f in v))}
    parts=[InnerPartition(frame,field,sub,bank,alg) for sub in split['inner']]
    score=SelectionScores(parts)
    score.evaluate([(spec,i) for spec in bank for i in range(len(GRID[alg]))],'fixed-input parameter search')
    new=pd.DataFrame(score.audit).assign(score_source='new inner evaluation')
    if alg!='LR':
        folder=RUN/'04_models'/split['name']/alg
        source=folder/('v23/new_inner_scores.csv.gz' if alg=='XGB' else 'inner_candidate_scores.csv.gz')
        spec=json.dumps(('fixed',NAMES['C_HBA1C']))
        old=read(source).query('spec==@spec').copy().sort_values('classifier_index')
        assert old.classifier_index.tolist()==list(range(len(GRID[alg])))
        for row in old.itertuples():
            score.all[(('fixed',NAMES['C_HBA1C']),row.classifier_index)]=(row.mean_inner_AUC,row.mean_inner_logloss,row.mean_inputs)
        new=pd.concat([new,old.assign(score_source=str(source.relative_to(RUN)))],ignore_index=True)
    return score,new.assign(algorithm=alg,strategy=new.spec.map(lambda s:CODES[json.loads(s)[1]]))

def run_fold(index):
    threadpool_limits(limits=1)
    data=read(RUN/'02_data/model_data.csv')
    split=js(RUN/'01_protocol/splits.json')['folds'][index];fold=split['name']
    folder=FOLDS/fold;folder.mkdir(exist_ok=True)
    tag={'repetition':index//5+1,'fold':index%5+1,'outer_id':fold}
    targets=data.outcome.to_numpy(int);ids=data.Patient_ID.to_numpy()
    archived=archives();summary=[];preds=[];inner=[];coeff=[]
    for alg in ('LR','RF','XGB'):
        original=RUN/'04_models'/fold/alg
        rows={(r['strategy'],r['objective']):r for r in fold_records(original)}
        train_test={kind:probabilities(original,kind) for kind in ('train','oof')}
        by_config={}
        def register(code,obj,k,features,inner_auc,inner_loss,tr,te,path,source,selector):
            name=key(alg,code,obj)
            record=dict(model=name,algorithm=alg,input_strategy=code,objective=('AUC_OPT' if obj=='auc' else 'LOGLOSS_OPT'),role=role(alg,code,obj),**tag,parameter_index=k,hyperparameters=json.dumps(GRID[alg][k],sort_keys=True),features=json.dumps(features),input_count=len(features),inner_mean_auc=inner_auc,inner_mean_logloss=inner_loss,selector=selector,estimator=str(path.relative_to(RUN)),fit_source=source)
            for kind,idx,p in [('train',split['train'],tr),('test',split['test'],te)]:
                ys=targets[idx];stat=core_performance(ys,p)
                record.update({kind+'_'+n:v for n,v in stat.items()})
                record[kind+'_n']=len(ys);record[kind+'_events']=int(ys.sum())
                preds.append(pd.DataFrame({'model':name,**tag,'partition':kind,'Patient_ID':ids[idx],'outcome':ys,'probability':p}))
            record['train_test_auc_gap']=record['train_auc']-record['test_auc'];summary.append(record)
        for a,code,obj in archived:
            if a!=alg:continue
            r=rows[(NAMES[code],obj)]
            k=r['parameter_index'];fs=list(r['features']);path=original/(r['model_id']+'.joblib')
            assert path.is_file() and r['parameters']==GRID[alg][k]
            if code in INPUTS:assert fs==INPUTS[code]
            values=[]
            for kind,keyidx in [('train','train'),('oof','test')]:
                d=train_test[kind];s=d[(d.strategy==NAMES[code])&(d.objective==obj)].set_index('patient_id').loc[ids[split[keyidx]]]
                np.testing.assert_array_equal(s.outcome,targets[split[keyidx]])
                values.append(s.p.to_numpy())
            register(code,obj,k,fs,r['inner_auc'],r['inner_logloss'],*values,path,'archived Good-R005',r['chosen_route'])
            if code in INPUTS:by_config[code,k]=(*values,path)
        score,audit=fixed_scores(data,split,alg);inner.append(audit.assign(**tag))
        for code,fs in INPUTS.items():
            spec=('fixed',NAMES[code]);candidates=[(spec,i) for i in range(len(GRID[alg]))]
            for obj in (('auc',) if alg=='LR' else ('auc','logloss')):
                winner=score.best(candidates,obj);k=winner[1];auc,loss,_=score.all[winner]
                if (alg,code,obj) in archived:
                    r=rows[(NAMES[code],obj)]
                    assert k==r['parameter_index'] and np.allclose([auc,loss],[r['inner_auc'],r['inner_logloss']],rtol=0,atol=1e-12)
                    continue
                if (code,k) in by_config:
                    tr,te,path=by_config[code,k]
                    source='same outer fit and parameter index; predictions reused'
                else:
                    tr,te,bundle=fit_external(data,split,fs,alg,k)
                    path=folder/f'{alg}_{code}_config{k:02d}.joblib';joblib.dump(bundle,path,compress=3)
                    source='new outer fit; '+('archived inner scores' if (alg,code)==('XGB','C_HBA1C') else 'new inner scores')
                    by_config[code,k]=(tr,te,path)
                    if alg=='LR' and code=='HBA1C':
                        beta=float(bundle['model'].coef_[0,0]);scale=float(bundle['scaler'].scale_[0]);mu=float(bundle['scaler'].mean_[0])
                        coeff.append(dict(**tag,model=key(alg,code,obj),standardized_coefficient=beta,training_mean=mu,training_sd=scale,coefficient_per_percent=beta/scale,intercept_unscaled=float(bundle['model'].intercept_[0])-beta*mu/scale))
                register(code,obj,k,fs,auc,loss,tr,te,path,source,'fixed inputs')
    save(pd.concat(inner),folder/'inner_scores.csv.gz')
    save(pd.DataFrame(coeff),folder/'lr_hba1c_coefficients.csv')
    save(pd.concat(preds),folder/'probabilities.csv.gz')
    save(pd.DataFrame(summary),folder/'model_configurations.csv')
    return fold

if __name__=='__main__':
    if not (RECORDS/'ARCHIVE_MATCH.csv').exists():
        from audit_inputs import audit
        audit()
    path=OUT/'training_progress.txt'
    manifest=js(RUN/'01_protocol/splits.json')['folds']
    todo=[i for i,s in enumerate(manifest) if not (FOLDS/s['name']/'model_configurations.csv').exists()]
    with path.open('a',encoding='utf-8') as log,ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 1)) as pool:
        for f in as_completed([pool.submit(run_fold,i) for i in todo]):
            name=f.result();line=f'{datetime.now().astimezone().isoformat(timespec="seconds")}  {name} complete'
            log.write(line+'\n');log.flush();print(line,flush=True)
