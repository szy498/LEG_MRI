"""Staged inner search, outer refit and participant-level prediction."""
from protocol import *
from selection import median_matrix
from forest import InnerForest,measures
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from collections import defaultdict

def model(alg,params,y):
    if alg=='RF':return RandomForestClassifier(**params,n_jobs=1,random_state=42)
    if alg=='LR':return LogisticRegression(**params,solver='liblinear',penalty='l2',class_weight='balanced',random_state=42,max_iter=5000,tol=1e-6)
    return XGBClassifier(**params,objective='binary:logistic',eval_metric='logloss',tree_method='hist',
             scale_pos_weight=(y==0).sum()/(y==1).sum(),n_jobs=1,random_state=42)

class InnerPartition:
    def __init__(self,data,fields,split,bank,alg):
        x=data[fields['features']].to_numpy(float)
        a,b=split['train'],split['valid'];z,imp=median_matrix(x[a]);v=imp.transform(x[b])
        if alg=='LR':
            scaler=StandardScaler().fit(z);z=scaler.transform(z);v=scaler.transform(v)
        self.z=z;self.v=v;self.y=data.outcome.to_numpy(int)[a];self.target=data.outcome.to_numpy(int)[b]
        self.index={f:i for i,f in enumerate(fields['features'])}
        self.alg=alg;self.bank=bank;self.cache={}
        self.forest=InnerForest(self.y) if alg=='RF' else None
    def evaluate(self,requests):
        to_fit=defaultdict(set);sets={}
        for spec,k in requests:
            fs=self.bank[spec];sets[spec]=fs
            if (fs,k) not in self.cache:to_fit[fs].add(k)
        for fs,configs in to_fit.items():
            ix=[self.index[f] for f in fs];z=self.z[:,ix];v=self.v[:,ix]
            if not fs:pred={k:np.full(len(self.target),self.y.mean()) for k in configs}
            elif self.alg=='RF':pred=self.forest.predict_configs(z,v,sorted(configs))
            else:pred={k:model(self.alg,GRID[self.alg][k],self.y).fit(z,self.y).predict_proba(v)[:,1] for k in sorted(configs)}
            for k,p in pred.items():self.cache[fs,k]=(*measures(self.target,p),len(fs))
        return [self.cache[sets[spec],k] for spec,k in requests]

class SelectionScores:
    def __init__(self,parts):
        self.parts=parts;self.all={};self.audit=[]
    def evaluate(self,requests,stage):
        keys=list(dict.fromkeys(requests));new=[key for key in keys if key not in self.all]
        if not new:return
        arr=np.array([p.evaluate(new) for p in self.parts])
        for j,key in enumerate(new):
            vals=arr[:,j];m=vals.mean(axis=0)
            self.all[key]=m
            self.audit.append(dict(stage=stage,spec=json.dumps(key[0]),classifier_index=key[1],
                       mean_inner_AUC=m[0],mean_inner_logloss=m[1],mean_inputs=m[2],
                       fold_AUC=json.dumps(vals[:,0].tolist()),fold_logloss=json.dumps(vals[:,1].tolist()),
                       fold_inputs=json.dumps(vals[:,2].astype(int).tolist())))
    def best(self,keys,objective):
        def order(key):
            a,ll,n=self.all[key]
            return (-round(a,12),round(ll,12),n) if objective=='auc' else (round(ll,12),-round(a,12),n)
        return min(keys,key=order)
