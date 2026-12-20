import numpy as np

def ci(x):
    return tuple(np.percentile(x,[2.5,97.5],axis=0))

def placement(y,score):
    pos=score[y==1,None];neg=score[None,y==0]
    return np.greater(pos,neg).astype(float)+.5*np.equal(pos,neg)

def logloss_individual(y,p):
    p=np.clip(p,1e-15,1-1e-15)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def delong_se(u):
    return np.sqrt(u.mean(axis=1).var(ddof=1)/u.shape[0]+u.mean(axis=0).var(ddof=1)/u.shape[1])

def auc_draws(u,wp,wn):
    return np.einsum('bi,ij,bj->b',wp,u,wn,optimize=True)/u.size

def holm(values):
    p=np.asarray(values,float);ix=np.argsort(p,kind='stable');adj=np.empty_like(p)
    adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    return adj
