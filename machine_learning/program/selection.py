"""Partition-local selection and trace records for all inner and outer fits."""
from protocol import *
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit,StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

def median_matrix(x):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    return imp.fit_transform(x),imp

def correlations(z):
    if z.shape[1]==0:return np.empty((0,0))
    r=rankdata(z,axis=0);r-=r.mean(axis=0)
    norm=np.sqrt((r*r).sum(axis=0));r/=np.where(norm>0,norm,1.)
    return np.clip(r.T@r,-1,1)

def filter_domain(x,names):
    if not names:return [],dict(retained=[],removed={},constant=[],high_pairs=[])
    z,_=median_matrix(x);rho=correlations(z)
    kept=[];link={};constant=[]
    for j,f in enumerate(names):
        if np.ptp(z[:,j])==0:constant.append(f);continue
        k=next((k for k in kept if abs(rho[j,k])>.90),None)
        if k is None:kept.append(j)
        else:link[f]=dict(representative=names[k],rho=float(rho[j,k]))
    pairs=[[names[i],names[j],float(rho[i,j])] for i,j in zip(*np.where(np.triu(abs(rho)>.90,1)))]
    return [names[k] for k in kept],dict(retained=[names[k] for k in kept],removed=link,constant=constant,high_pairs=pairs)

def components(names,pairs):
    parent={f:f for f in names}
    def find(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]];v=parent[v]
        return v
    for a,b,_ in pairs:
        if a in parent and b in parent:parent[find(b)]=find(a)
    out={}
    for f in names:out.setdefault(find(f),[]).append(f)
    return [v for v in out.values() if len(v)>1]

def lasso(z,y,names):
    if not names:return {str(v):{} for v in CS}
    x,_=median_matrix(z)
    xs=StandardScaler().fit_transform(x)
    out={}
    for v in CS:
        clf=LogisticRegression(C=v,penalty='l1',solver='liblinear',class_weight='balanced',max_iter=5000,tol=1e-6,random_state=42).fit(xs,y)
        out[str(v)]={f:float(b) for f,b in zip(names,clf.coef_[0]) if abs(b)>1e-8}
    return out

def auc_fast(y,p):
    positive=p[y==1,None];negative=p[None,y==0]
    return ((positive>negative).sum()+.5*(positive==negative).sum())/(positive.shape[0]*negative.shape[1])

def oob_scores(z,y,names,groups,seed=1049):
    """Per-tree permutations use ONLY that tree's out-of-bag participants.
    Ensemble OOB probability for each patient uses the same trees before/after.
    Trees not splitting any group member have exactly zero change."""
    z=np.ascontiguousarray(median_matrix(z)[0],dtype=np.float32)
    rf=RandomForestClassifier(**BASE,n_jobs=1,random_state=42).fit(z,y)
    ix={f:i for i,f in enumerate(names)}
    cols=[np.array([ix[f] for f in group],int) for group in groups]
    feats_by_col={}
    for k,indices in enumerate(cols):
        for j in indices:feats_by_col.setdefault(j,[]).append(k)
    m=len(y);reps=3;total=np.zeros(m);n=np.zeros(m,int)
    delta=np.zeros((len(groups),reps,m));rng=np.random.default_rng(seed)
    for tree,sampled in zip(rf.estimators_,rf.estimators_samples_):
        oob=np.flatnonzero(np.bincount(sampled,minlength=m)==0)
        if not len(oob):continue
        x=z[oob];t=tree.tree_;pred=t.predict(x)[:,1]
        total[oob]+=pred;n[oob]+=1
        used=np.unique(t.feature[t.feature>=0])
        active=sorted({k for j in used for k in feats_by_col.get(j,[])})
        perm=[rng.permutation(len(x)) for _ in range(reps)]
        if not active:continue
        work=np.tile(x,(len(active),reps,1,1))
        for a,k in enumerate(active):
            use=np.intersect1d(cols[k],used,assume_unique=True)
            for v,order in enumerate(perm):work[a,v][:,use]=x[order][:,use]
        out=t.predict(work.reshape(-1,len(names)))[:,1].reshape(len(active),reps,len(x))
        for a,k in enumerate(active):delta[k][:,oob]+=out[a]-pred
    if (n==0).any():raise ValueError('OOB pilot has uncovered participants')
    base=total/n;raw=auc_fast(y,base)
    return [dict(members=group,baseline_oob_auc=raw,permutation_auc_drop=[float(raw-auc_fast(y,base+d/n)) for d in changes],
                 importance=float(np.mean([raw-auc_fast(y,base+d/n) for d in changes])))
            for group,changes in zip(groups,delta)]

def bank(frame,fields,indices,with_imaging_only=True,with_grouped=True):
    part=frame.iloc[indices];y=part.outcome.to_numpy(int);ids=part.Patient_ID.tolist()
    q,r=fields['Q'],fields['R'];data=part[fields['features']].to_numpy(float)
    lookup={f:i for i,f in enumerate(fields['features'])}
    def matrix(names,ix=None):
        a=data if ix is None else data[ix]
        return a[:,[lookup[f] for f in names]]
    record=dict(train_ids=ids,correlation={},stability={},lasso={},subfolds=[],oob={},oob_image={})
    keep={}
    def filtering(dom,names,ix):
        fs,details=filter_domain(matrix(names,ix),names)
        return fs,details
    splits=list(StratifiedShuffleSplit(n_splits=10,train_size=.8,random_state=42).split(y,y))
    for dom,names in [('Q',q),('R',r)]:
        keep[dom],details=filtering(dom,names,None);record['correlation'][dom]=details
        groups=components(names,details['high_pairs']);subrecords=[];freq=Counter()
        for a,_ in splits:
            fs,rec=filtering(dom,names,a);freq.update(fs)
            subrecords.append(dict(train_ids=[ids[j] for j in a],retained=fs,
                                   representative={f:u['representative'] for f,u in rec['removed'].items()}))
        record['stability'][dom]=dict(ten_subsamples=subrecords,counts={f:freq[f] for f in names},
                  groups=[dict(members=g,full_representatives=[f for f in g if f in keep[dom]],
                        representatives_by_sample=[[f for f in g if f in sub['retained']] for sub in subrecords]) for g in groups])
        record['lasso'][dom]=lasso(matrix(keep[dom]),y,keep[dom])
    for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(y,y):
        sub=dict(train_ids=[ids[j] for j in a],valid_ids=[ids[j] for j in b])
        for dom,names in [('Q',q),('R',r)]:
            fs,rec=filtering(dom,names,a)
            sub[dom]=dict(retained=fs,removed=rec['removed'],lasso=lasso(matrix(fs,a),y[a],fs))
        record['subfolds'].append(sub)
    for dom,names in keep.items():
        contexts=[('oob',CLIN),('oob_image',[])] if with_imaging_only else [('oob',CLIN)]
        for key,clinical in contexts:
            inputs=names+clinical
            record[key][dom]=rank_domain(matrix(inputs),y,inputs,names)
    allim=q+r
    full,_=median_matrix(matrix(allim));rho=correlations(full)
    cross=[[q[i],r[j],float(rho[i,len(q)+j])] for i,j in zip(*np.where(np.abs(rho[:len(q),len(q):])>.90))]
    record['cross_domain_high_pairs']=cross
    pairs=record['correlation']['Q']['high_pairs']+record['correlation']['R']['high_pairs']+cross
    groups=components(allim,pairs)
    record['oob']['correlated_groups']=oob_scores(matrix(allim+CLIN),y,allim+CLIN,groups) if groups and with_grouped else []
    return record

def prepare_fold(task):
    root,oi=task;root=Path(root)
    folder=root/'03_selection'/foldname(oi);folder.mkdir(parents=True,exist_ok=True)
    frame,fields=root_data(root);split=read_json(root/'01_protocol/splits.json')['folds'][oi]
    with threadpool_limits(limits=1):
        for name,ix in [('outer',split['train'])]+[(f'inner{j:02d}',s['train']) for j,s in enumerate(split['inner'],1)]:
            dest=folder/(name+'.json.gz')
            if dest.is_file():continue
            temp=folder/(name+'.partial.json.gz');write_json(temp,bank(frame,fields,ix));temp.replace(dest)
    return oi

def rank_domain(x,y,inputs,candidates):
    scores=oob_scores(x,y,inputs,[[f] for f in candidates]) if candidates else []
    scores.sort(key=lambda row:(-row['importance'],priority(row['members'][0])))
    return dict(ranking=[row['members'][0] for row in scores],scores=scores)

def parallel(root,workers,func,stage,completed_fold=None):
    import time
    root=Path(root)
    def done(i):
        fold=foldname(i)
        if func.__name__=='prepare_fold':
            return all((root/'03_selection'/fold/(s+'.json.gz')).is_file() for s in ['outer']+[f'inner{x:02d}' for x in range(1,11)])
        if func.__name__=='fit_fold':
            return all((root/'04_models'/fold/a/'complete.json').is_file() for a in GRID)
        return (root/'05_explanation'/fold/'complete.json').is_file()
    already_saved=completed_fold or done
    pending=[i for i in range(50) if not already_saved(i)]
    completed=50-len(pending)
    if not pending:return
    queue=iter(pending);active=set()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while True:
            while len(active)<workers and not (root/'.pause_requested').exists():
                i=next(queue,None)
                if i is None:break
                active.add(ex.submit(func,(str(root),i)))
            if not active:break
            finished,active=wait(active,return_when=FIRST_COMPLETED)
            for f in finished:
                oi=f.result();completed+=1
                line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {stage}  {completed}/50  {foldname(oi)}'
                print(line,flush=True)
                with (root/'progress.log').open('a',encoding='utf-8') as fp:fp.write(line+'\n')
    if completed<50 and (root/'.pause_requested').exists():raise SystemExit(75)
if __name__=='__main__':
    root=Path(sys.argv[1]);(root/'03_selection').mkdir(exist_ok=True)
    parallel(root,int(sys.argv[2]),prepare_fold,'筛选')
