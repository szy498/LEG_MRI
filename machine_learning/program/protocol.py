"""Protocol nested MRI classification. Column and search priorities are fixed before fitting."""
from pathlib import Path
import os,sys,json,gzip,itertools
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd

VERSION='nested MRI classification'
PLAN_CV_SEEDS={'mode':'plan','outer':42,'inner':7}

def validation_seeds(mode,outer):
    """Keep 42 replayable as the original 42/7 pair; other numbers define their own inner stream."""
    if outer==PLAN_CV_SEEDS['outer']:
        inner=PLAN_CV_SEEDS['inner']
    else:
        inner=int(np.random.SeedSequence(outer,spawn_key=(1,)).generate_state(1)[0])
    return {'mode':mode,'outer':outer,'inner':inner}

CLIN=['Age','Sex','BMI']
HBA='HbA1c'
PAIR=['IMAT_to_Muscle_Ratio_pct','SMFF_25perc']
POOL=['IMAT_to_Muscle_Ratio_pct','IMAT_pct_Tissue','SMFF_median','SMFF_25perc',
      'SMFF_std','Subcutaneous_pct_Tissue','Muscle_pct_Tissue']
COMPARTMENTS={POOL[0],POOL[1],POOL[-2],POOL[-1]}
Q_ORDER=['IMAT_to_Muscle_Ratio_pct','IMAT_pct_Tissue','Subcutaneous_pct_Tissue','SMFF_mean',
         'SMFF_median','SMFF_25perc','SMFF_75perc','SMFF_std','SMFF_wf',
         'Subcutaneous_to_Muscle_Ratio_pct','Muscle_pct_Tissue','Fat_pct_Tissue','Fat_to_Muscle_Ratio','IMAT_Fraction_pct']
DESCRIPTORS={
 'shape':['Flatness','Sphericity'],
 'firstorder':['Median','InterquartileRange','RobustMeanAbsoluteDeviation','10Percentile','90Percentile',
               'Mean','MeanAbsoluteDeviation','RootMeanSquared','Variance','Skewness','Kurtosis','Entropy','Uniformity'],
 'glcm':['Correlation','Idmn','Idn','Idm','Id','Contrast','DifferenceAverage','DifferenceVariance','JointEntropy',
         'DifferenceEntropy','SumEntropy','JointEnergy','InverseVariance','JointAverage','SumAverage','SumSquares',
         'Autocorrelation','ClusterTendency','Imc1','Imc2','MCC','MaximumProbability','ClusterShade','ClusterProminence']}
FILES=['clinic.xlsx','direc_quan.xlsx','shape_features.xlsx','firstorder_features.xlsx','glcm_features.xlsx']
CS=[.03,.1,.3,1.,3.,10.]
KS=[3,5,8,12,20]
# The reference and one-factor contrasts permit interpretation of the regularization search.
BASE=dict(n_estimators=300,max_depth=5,min_samples_leaf=4,min_samples_split=6,
          max_features='sqrt',max_samples=.8,class_weight=None)
RF_GRID=[BASE.copy()]
for key,vals in dict(min_samples_leaf=[2,3,5,8],max_depth=[3,None],min_samples_split=[4,10],
                     max_features=[.5,.7,1.0],max_samples=[.7,1.0],class_weight=['balanced'],
                     n_estimators=[500,800]).items():
    for v in vals:RF_GRID.append(dict(BASE,**{key:v}))
for n,d,l,s,m,b,w in [(500,3,2,4,.7,.7,None),(500,5,3,6,.5,.8,'balanced'),
                        (800,None,5,10,.7,1.,None),(500,None,8,10,1.,.8,'balanced'),
                        (300,3,4,10,1.,1.,None),(800,5,2,4,'sqrt',.7,'balanced')]:
    RF_GRID.append(dict(n_estimators=n,max_depth=d,min_samples_leaf=l,min_samples_split=s,
                        max_features=m,max_samples=b,class_weight=w))
LR_GRID=[dict(C=v) for v in [.01,.05,.1,.5,1,2,5,10]]
XGB_GRID=[dict(max_depth=d,min_child_weight=m,learning_rate=l,n_estimators=n,subsample=.8,colsample_bytree=.8)
          for d,m,l,n in [(2,1,.03,150),(2,3,.05,150),(3,1,.03,150),(3,3,.05,150),
                           (2,3,.03,250),(3,5,.03,250)]]
GRID={'RF':RF_GRID,'LR':LR_GRID,'XGB':XGB_GRID}
TECH={'shape':'Flatness / Sphericity','firstorder_exclude':['Maximum','Minimum','Range','Energy','TotalEnergy']}
def eligible(f,family):
    desc=f.rsplit('_',1)[-1]
    if family=='shape' and desc not in DESCRIPTORS['shape']:return 'Outside prespecified two-shape panel'
    if family=='firstorder' and desc in TECH['firstorder_exclude']:return 'Extreme or volume-dependent first-order descriptor'
    return ''
def family(f):
    return next((k for k in DESCRIPTORS if '_'+k+'_' in f),'Q')
def priority(f):
    fam=family(f);seq=Q_ORDER if fam=='Q' else DESCRIPTORS[fam]
    desc=f if fam=='Q' else f.rsplit('_',1)[-1]
    tissue=0 if f.startswith('Muscle_') else 1 if f.startswith('IMAT_') else 2
    return (['Q','firstorder','shape','glcm'].index(fam),seq.index(desc) if desc in seq else len(seq),
            tissue,0 if '_Water_' in f else 1,f)
def panels():
    return {k:[list(p) for p in itertools.combinations(POOL,k) if len(COMPARTMENTS.intersection(p))<3] for k in (1,2,3)}
def write_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    with (gzip.open(p,'wt',encoding='utf8') if p.suffix=='.gz' else p.open('w',encoding='utf8')) as f:
        json.dump(value,f,ensure_ascii=False,default=convert,separators=(',',':'))
def read_json(path):
    p=Path(path)
    with (gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8')) as f:return json.load(f)
def csv(rows,path,columns=None):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    df.to_csv(path,index=False,encoding='utf-8-sig')
def foldname(i):return f'rep{i//5+1:02d}_fold{i%5+1}'
def root_data(root):
    frame=pd.read_csv(Path(root)/'02_data/model_data.csv',float_precision='round_trip',dtype={'Patient_ID':str})
    return frame,read_json(Path(root)/'02_data/fields.json')
