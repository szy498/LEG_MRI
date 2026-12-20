"""Compare already tuned RF candidates using predictions exclusively inside the outer training sample."""
from revision_fit import *
from models import InnerPartition
from statistics_rf import calibration
from collections import defaultdict

def choose(candidates,summary):
    g=summary.loc[candidates].copy()
    g=g[g.AUC>=g.AUC.max()-.010-1e-12]
    g=g[g.Brier<=g.Brier.min()+.005+1e-12]
    g=g[g.nonnegative_gap<=g.nonnegative_gap.min()+.020+1e-12]
    if g.slope_distance.notna().any():g=g[g.slope_distance<=g.slope_distance.min()+.15+1e-12]
    return g.sort_values(['average_inputs','AUC','logloss'],ascending=[True,False,True],kind='stable').index[0]
def decide(task):
    root,i=task;root=Path(root);out=root/'04_models'/foldname(i)
    dest=out/'inner_decision.json'
    if dest.exists():return i
    data,fields=root_data(root);sp=read_json(root/'01_protocol/splits.json')['folds'][i]
    candidates=CORE+COMPACT_INPUTS;lookup={r['strategy']:r for r in read_json(out/'RF/models.json') if r['objective']=='auc'}
    inputs={v['strategy']:v['features'] for v in read_json(out/'RF/chosen_inner_inputs.json.gz') if v['objective']=='auc'}
    g=decision_table(data,fields,sp,lookup,inputs,candidates)
    picks={k:choose(v,g) for k,v in [(COMPACT,COMPACT_INPUTS),(OVERALL,candidates)]}
    csv(g.reset_index(),out/'inner_RF_decision_table.csv');write_json(dest,picks)
    return i

def decision_table(data,fields,sp,lookup,inputs,candidates):
    n=len(data);votes={s:[] for s in candidates};pooled={s:np.zeros(n) for s in candidates}
    ys=data.outcome.to_numpy(int)
    with threadpool_limits(limits=1):
        for j,inner in enumerate(sp['inner'],1):
            p=InnerPartition(data,fields,inner,{},'RF')
            grouped=defaultdict(set);keys={}
            for s in candidates:
                row=lookup[s];k=row['parameter_index']
                fs=tuple(inputs[s][j-1])
                keys[s]=fs,k;grouped[fs].add(k)
            cache={}
            for fs,ks in grouped.items():
                if fs:
                    ix=[p.index[f] for f in fs];z=p.z[:,ix];both=np.vstack((z,p.v[:,ix]))
                    pred=p.forest.predict_configs(z,both,sorted(ks))
                else:pred={k:np.full(len(p.y)+len(p.target),p.y.mean()) for k in ks}
                for k,v in pred.items():cache[fs,k]=v[:len(p.y)],v[len(p.y):]
            for s,key in keys.items():
                tr,va=cache[key];a,ll=measures(p.target,va);ta=measures(p.y,tr)[0]
                votes[s].append([a,ll,np.mean((va-p.target)**2),ta-a,len(key[0])]);pooled[s][inner['valid']]+=va
    rows=[]
    for s in candidates:
        a,ll,b,g,nf=np.mean(votes[s],axis=0);row=lookup[s]
        assert abs(a-row['inner_auc'])<1e-10 and abs(ll-row['inner_logloss'])<1e-8,(s,a,row['inner_auc'])
        tr=sp['train'];ic,slope,_=calibration(ys[tr],pooled[s][tr]/2)
        rows.append(dict(strategy=s,AUC=a,logloss=ll,Brier=b,mean_gap=g,nonnegative_gap=max(g,0),calibration_intercept=ic,
                         slope=slope,slope_distance=abs(slope-1),average_inputs=nf))
    return pd.DataFrame(rows).set_index('strategy')
if __name__=='__main__':
    root=Path(sys.argv[1]);parallel(root,int(sys.argv[2]),decide,'训练内简约及整体 RF',lambda i:(root/'04_models'/foldname(i)/'inner_decision.json').exists())
