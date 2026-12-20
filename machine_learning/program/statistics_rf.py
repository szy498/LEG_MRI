from protocol import *
from forest import measures
from scipy.optimize import minimize,brentq
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,roc_curve
from collections import Counter
KEY=['algorithm','strategy','objective']

def calibration(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6))
    citl=brentq(lambda a:(expit(a+z)-y).mean(),-35,35)
    if z.std()<1e-12:return np.nan,np.nan,citl
    X=np.column_stack((np.ones(len(y)),z))
    def loss(b):
        eta=X@b
        return np.logaddexp(0,eta).sum()-y@eta,X.T@(expit(eta)-y)
    fit=minimize(loss,[0.,1.],jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':2000})
    return *map(float,fit.x),citl

def metrics(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);cl=p>=.5
    sn=cl[y==1].mean();sp=(~cl[y==0]).mean()
    inter,slope,citl=calibration(y,p);auc,ll=measures(y,p)
    return dict(auc=auc,accuracy=(cl==y).mean(),sensitivity=sn,specificity=sp,balanced_accuracy=(sn+sp)/2,brier=np.mean((p-y)**2),
                logloss=ll,calibration_intercept=inter,calibration_slope=slope,calibration_in_the_large=citl)
def resample(p,y,d):
    pos,neg,ip,ineg,wp,wn=d
    a=p[pos,None];b=p[None,neg];u=(a>b)+.5*(a==b)
    auc=np.einsum('bi,ij,bj->b',wp,u,wn,optimize=True)/(len(pos)*len(neg))
    se=(p[ip]>=.5).mean(axis=1);sp=(p[ineg]<.5).mean(axis=1)
    bri=(((p[ip]-1)**2).sum(axis=1)+(p[ineg]**2).sum(axis=1))/len(y)
    return dict(auc=auc,accuracy=(se*len(pos)+sp*len(neg))/len(y),sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,brier=bri)
def holm(values):
    p=np.asarray(values,float);ix=np.argsort(p,kind='stable');adj=np.empty_like(p)
    adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    return adj
def spread(x):
    a=np.asarray(x,float)
    return dict(mean=a.mean(),sd=a.std(ddof=1),median=np.median(a),q1=np.percentile(a,25),q3=np.percentile(a,75),min=a.min(),max=a.max())
