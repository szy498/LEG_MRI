"""Good-R005 HbA1c supplement. All paths are relative to the saved run."""
import os
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parents[1]
RUN=OUT.parent
SRC=RUN/'06_statistics'
RECORDS=OUT/'Records'
FOLDS=OUT/'Outer_folds'
FIG=OUT/'HbA1c_Figures'
for folder in (RECORDS,FOLDS,FIG):
    folder.mkdir(exist_ok=True)
sys.path.insert(0,str(RUN/'program'))
def read(path):
    return pd.read_csv(path,float_precision='round_trip')
def js(path):
    return json.loads(Path(path).read_text('utf-8-sig'))
def save(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig')
def key(alg,strat,obj='auc'):
    return f'{alg}_{strat}_{"AUC_OPT" if obj=="auc" else "LOGLOSS_OPT"}'
RAW='RAW_HBA1C'
NAMES={'C':'Clinical only','HBA1C':'HbA1c only','C_HBA1C':'Clinical + HbA1c','QR':'Quantitative + Radiomics','QRC':'Quantitative + Radiomics + Clinical','QRC_HBA1C':'Quantitative + Radiomics + Clinical + HbA1c','QC_HBA1C':'Quantitative + Clinical + HbA1c','FIXED2_C_HBA1C':'Fixed double + Clinical + HbA1c','NESTED2_C_HBA1C':'Nested double + Clinical + HbA1c'}
CODES={v:k for k,v in NAMES.items()}
INPUTS={'HBA1C':['HbA1c'],'C_HBA1C':['Age','Sex','BMI','HbA1c']}
def role(alg,strategy,objective):
    if objective=='logloss':return 'Log-loss sensitivity'
    if strategy in INPUTS:return 'Primary HbA1c probability model'
    if alg=='XGB' and strategy in ('QR','QRC','QRC_HBA1C'):return 'MRI comparator'
    if strategy=='C':return 'Clinical baseline'
    return 'Historical family reference'
def archives():
    return [(a,'C','auc') for a in ('LR','RF','XGB')]+[('XGB',s,'auc') for s in ('QR','QRC','QRC_HBA1C')]+[('RF',s,'auc') for s in ('QC_HBA1C','QRC_HBA1C','FIXED2_C_HBA1C','NESTED2_C_HBA1C')]+[('RF','C_HBA1C','auc'),('RF','C_HBA1C','logloss'),('XGB','C_HBA1C','auc')]
