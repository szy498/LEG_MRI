"""Inner grid evaluation using the same sklearn 1.6.1 CART builders and tree seeds as the public RF.
The public estimator is used for all saved outer forests and the OOB selector."""
from protocol import *
from functools import lru_cache
from sklearn.tree import _criterion,_splitter,_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn import __version__ as sklearn_version
from scipy.stats import rankdata
NCLASS=np.array([2],dtype=np.intp)
TREE_SEEDS=np.random.RandomState(42).randint(np.iinfo(np.int32).max,size=max(c['n_estimators'] for c in RF_GRID))
class SplitSeed:
    def __init__(self,seed):self.value=int(np.random.RandomState(seed).randint(0,2147483647))
    def randint(self,*args):return self.value
SPLIT_SEEDS=[SplitSeed(s) for s in TREE_SEEDS]
@lru_cache(maxsize=24)
def bag_counts(n,b):
    return np.ascontiguousarray([np.bincount(np.random.RandomState(s).randint(0,n,b,dtype=np.int32),minlength=n) for s in TREE_SEEDS],dtype='d')
def measures(y,p):
    p=np.asarray(p,dtype='d');a=p[y==1,None];b=p[None,y==0]
    auc=((a>b).sum()+.5*(a==b).sum())/a.size/b.size
    p=np.clip(p,1e-15,1-1e-15)
    loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
    return float(auc),float(loss)
class InnerForest:
    def __init__(self,y):
        self.y=np.asarray(y,dtype='d').reshape(-1,1);n=len(y)
        self.weights={}
        for frac in [.7,.8,1.]:
            nb=max(1,round(n*frac))
            count=bag_counts(n,nb)
            self.weights[nb,None]=count
            self.weights[nb,'balanced']=count*(n/(2*np.bincount(y)[y]))[None,:]
    def predict_configs(self,x,valid,indices):
        x=np.ascontiguousarray(x,dtype='f');valid=np.ascontiguousarray(valid,dtype='f')
        if sklearn_version!='1.6.1':
            return {i:RandomForestClassifier(**RF_GRID[i],random_state=42,n_jobs=1).fit(x,self.y.ravel()).predict_proba(valid)[:,1] for i in indices}
        groups={};p=x.shape[1];N=len(self.y)
        for i in indices:
            cfg=RF_GRID[i];mf=cfg['max_features'];leaf=cfg['min_samples_leaf']
            key=(max(1,int(np.sqrt(p) if mf=='sqrt' else mf*p)),leaf,max(2*leaf,cfg['min_samples_split']),
                 cfg['max_depth'] or 2147483647,round(cfg['max_samples']*N),cfg['class_weight'])
            groups.setdefault(key,{}).setdefault(cfg['n_estimators'],[]).append(i)
        preds={}
        for (mf,leaf,split,depth,nb,weight),limits in groups.items():
            total=np.zeros(len(valid));weights=self.weights[nb,weight]
            for j in range(max(limits)):
                splitter=_splitter.BestSplitter(_criterion.Gini(1,NCLASS),mf,leaf,0.,SPLIT_SEEDS[j],None)
                tree=_tree.Tree(p,NCLASS,1)
                _tree.DepthFirstTreeBuilder(splitter,split,leaf,0.,depth,0.).build(tree,x,self.y,weights[j],None)
                total+=tree.predict(valid)[:,1]
                if j+1 in limits:
                    v=total/(j+1)
                    for i in limits[j+1]:preds[i]=v
        return preds

def verify(root):
    from sklearn.impute import SimpleImputer
    df,fields=root_data(root);idx=read_json(Path(root)/'01_protocol/splits.json')['folds'][0]['inner'][0]
    a,b=idx['train'],idx['valid'];fs=POOL+CLIN
    imp=SimpleImputer(strategy='median')
    x=imp.fit_transform(df.iloc[a][fs]);v=imp.transform(df.iloc[b][fs]);y=df.iloc[a].outcome.to_numpy()
    fast=InnerForest(y).predict_configs(x,v,range(len(RF_GRID)));rows=[]
    for i,params in enumerate(RF_GRID):
        public=RandomForestClassifier(random_state=42,n_jobs=1,**params).fit(x,y).predict_proba(v)[:,1]
        error=float(np.max(np.abs(public-fast[i])))
        rows.append(dict(configuration=i,max_probability_difference=error))
    csv(rows,Path(root)/'01_protocol/inner_RF_equivalence.csv')
    print(max(r['max_probability_difference'] for r in rows))
    if max(r['max_probability_difference'] for r in rows)>1e-12:raise RuntimeError('RF probability disagreement')
if __name__=='__main__':verify(sys.argv[1])
