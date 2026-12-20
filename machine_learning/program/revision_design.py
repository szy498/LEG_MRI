"""Prespecified clinical strategies, screening rules and paired comparison families."""
from protocol import *
from sklearn.model_selection import RepeatedStratifiedKFold

CORE=['Clinical only','Quantitative only','Radiomics only','Quantitative + Radiomics','Quantitative + Clinical','Radiomics + Clinical','Quantitative + Radiomics + Clinical']
C,Q,R,QR,QC,RC,FULL=CORE
IMAT='Fixed single: IMAT-to-muscle + Clinical'
SMFF='Fixed single: SMFF P25 + Clinical'
PAIR_C='Fixed double + Clinical'
PAIR_I='Fixed double imaging only'
TRIPLE='Fixed triple + Clinical'
N1='Nested single + Clinical'
N2='Nested double + Clinical'
N3='Nested triple + Clinical'
COMPACT='Inner-selected parsimonious RF'
OVERALL='Inner-selected overall RF'
HBC='Clinical + HbA1c'
HBQ='Quantitative + Clinical + HbA1c'
HBF='Quantitative + Radiomics + Clinical + HbA1c'
HBP='Fixed double + Clinical + HbA1c'
HBN='Nested double + Clinical + HbA1c'
COOK_ID=os.environ.get('LEG_MRI_EXCLUDED_PARTICIPANT', '')
SPHERICITY=('Muscle_original_shape_Sphericity','IMAT_original_shape_Sphericity')
GUIDED='RF-guided XGBoost'
ORIGINAL_POOL='RF without family nominations'
UPDATED_POOL='RF with three family nominations'

def guided(group):return group+' | '+GUIDED
def ablated(group):return group+' | '+ORIGINAL_POOL
def nominated(group):return group+' | '+UPDATED_POOL
def strategy_route(algorithm,strategy):
    if strategy.endswith(GUIDED):return 'RF-guided'
    if strategy.endswith(ORIGINAL_POOL):return 'Original RF candidate pool'
    if strategy.endswith(UPDATED_POOL):return 'Three family nominations'
    if algorithm=='XGB':return 'Independent'
    if algorithm=='LR' and strategy in R_GROUPS:return 'RF-guided'
    return 'Primary'
ROUTE_A='domain LASSO'
ROUTE_B='domain OOB'
def route_name(core,route):return core+' | '+route
COMPACT_INPUTS=[IMAT,SMFF,PAIR_C,TRIPLE,N1,N2,N3]
LEADING=[*CORE,PAIR_C,COMPACT,OVERALL]
FIX3=[*PAIR,'Subcutaneous_pct_Tissue']
FIXED_INPUTS={C:CLIN,IMAT:[PAIR[0],*CLIN],SMFF:[PAIR[1],*CLIN],PAIR_C:[*PAIR,*CLIN],PAIR_I:PAIR,TRIPLE:[*FIX3,*CLIN],HBC:[*CLIN,HBA],HBP:[*PAIR,*CLIN,HBA]}
R_FAMILIES=('shape','firstorder','glcm')
R_GROUPS=(R,RC,QR,FULL)
Q_BASE={QR:Q,FULL:QC}
FAMILIES={'Core strategies':[(CORE[j],CORE[i]) for i in range(7) for j in range(i+1,7)],
 'Parsimonious phenotypes':[(N1,IMAT),(N2,PAIR_C),(N3,TRIPLE),(PAIR_C,IMAT),(PAIR_C,SMFF),(TRIPLE,PAIR_C),(N2,N1),(N3,N2),(PAIR_C,QC),(PAIR_C,PAIR_I)],
 'Selection routes':[(route_name(s,ROUTE_B),route_name(s,ROUTE_A)) for s in [Q,QC]],
 'HbA1c clinical reference':[(HBC,C),(HBQ,HBC),(HBF,HBC),(HBP,HBC),(HBN,HBC)]}

def paired_families():
    families={name:[('RF',a,'RF',b) for a,b in pairs] for name,pairs in FAMILIES.items()}
    families['HbA1c clinical reference'].append(('XGB',HBF,'XGB',HBC))
    families['Final RF vs clinical']=[('RF',name,a,C) for name in [COMPACT,OVERALL] for a in ['RF','LR']]+[('RF',N2,'RF',C)]
    families['XGB vs RF']=[('XGB',s,'RF',s) for s in CORE]
    families['XGB incremental']=[('XGB',a,'XGB',b) for a,b in [(QC,C),(FULL,C),(QR,Q),(FULL,QC),(RC,QC)]]
    return families

def validation_partitions(indices,outcomes,settings):
    """Yield absolute participant indices for outer, inner and quantitative-baseline validation."""
    folds,repeats,seed=settings
    indices=np.asarray(indices,dtype=int)
    cv=RepeatedStratifiedKFold(n_splits=folds,n_repeats=repeats,random_state=seed)
    for train,valid in cv.split(indices,outcomes[indices]):
        yield indices[train],indices[valid]

def search_settings(cv_seeds=None):
    seeds=PLAN_CV_SEEDS if cv_seeds is None else cv_seeds
    return dict(version=VERSION,cv_seeds=dict(seeds),outer=[5,10,seeds['outer']],inner=[5,2,seeds['inner']],anchor_inner=[5,2,seeds['inner']],seed_model=42,
        classification_threshold=.5,bootstrap_replicates=5000,seed_bootstrap=20261128,
        rho=.90,subsampling=[10,.8,42],lasso_C=CS,lasso_votes=[0,4,5],oob_k=KS,
        radiomics_candidate_families=list(R_FAMILIES),family_nominees=2,allow_zero_R=True,
        quantitative_fusion_base=Q_BASE,radiomics_transfer='LR and the guided XGBoost comparator use the primary RF rule. Main XGBoost selects independently using XGB_GRID[0] then all six configurations.',
        pilot_forest=BASE,rf_grid=RF_GRID,lr_grid=LR_GRID,xgb_grid=XGB_GRID,
        objectives={'RF':['auc','logloss'],'LR':['auc'],'XGB':['auc']},core=CORE,
        candidate_panels=panels(),paired_families=paired_families(),focus=[(FULL,QC),(RC,QC)],
        cook_reference=dict(patient_id=COOK_ID,source='Caller-supplied prespecified exclusion',models=[QC,FULL,COMPACT]),
        xgb_reference_index=0,hba1c_observed_marker=HBA,ablation_models=[RC,FULL],sphericity_variables=SPHERICITY,
        fixed_inputs=FIXED_INPUTS,technical=TECH,priorities={'quantitative':Q_ORDER,**DESCRIPTORS})
