"""Refit only XGB Fixed double + Clinical on the original 50 outer splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

MODULE=Path(__file__).resolve().parents[1]
RUN=MODULE.parent
sys.path.insert(0,str(RUN/"program"))
from protocol import read_json, root_data, foldname, GRID
from revision_design import PAIR_C, PAIR, CLIN, COOK_ID
from influence_prepare import trim_split
from revision_fit import fit_external, InnerPartition, SelectionScores
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
import pandas as pd
import numpy as np
import joblib

def archive_probs(folder,sample,index):
    name="train" if sample=="train" else "oof"
    t=pd.read_csv(folder/(name+".csv.gz"),float_precision="round_trip")
    return t.loc[t.strategy.eq(PAIR_C)&t.objective.eq("auc")].set_index("patient_id").loc[index,"p"].to_numpy()

def refit_fold(i,original,data,fields,removed):
    fold=foldname(i)
    out=MODULE/"Outer_folds"/fold
    out.mkdir(parents=True,exist_ok=True)
    folder=RUN/"04_models"/fold/"XGB"
    old=next(z for z in read_json(folder/"models.json") if z["strategy"]==PAIR_C and z["objective"]=="auc")
    fixed=tuple(old["features"])
    assert fixed==tuple(PAIR+CLIN)
    spec=tuple(old["rule"])
    split=trim_split(original,removed)
    split["inner"]=[trim_split(z,removed) for z in original["inner"]]
    # Both the main QRC deletion analysis and this analysis use this exact partition.
    prior_split=read_json(RUN/"07_influence_refit"/fold/"split.json")["split"]
    assert split==prior_split
    inner=split["inner"];outer_training=set(split["train"]); outer_test=set(split["test"])
    assert not outer_training.intersection(outer_test) and removed not in outer_training|outer_test
    assert len(inner)==10
    for part in inner:
        assert set(part["train"])|set(part["valid"])==outer_training
        assert set(part["train"]).isdisjoint(part["valid"])
    changed=removed in original["train"]
    archived=pd.read_csv(folder/"inner_candidate_scores.csv.gz",float_precision="round_trip")
    archived=archived[archived.spec.isin([json.dumps(spec)])].sort_values("classifier_index").copy()
    assert len(archived)==len(GRID["XGB"])
    if changed:
        parts=[InnerPartition(data,fields,part,{spec:fixed},"XGB") for part in inner]
        scores=SelectionScores(parts)
        keys=[(spec,k) for k in range(len(GRID["XGB"]))]
        scores.evaluate(keys,"classifier_refinement")
        _,choice=scores.best(keys,"auc");audit=pd.DataFrame(scores.audit)
        procedure="reselected on reduced training partition"
    else:
        choice=old["parameter_index"];audit=archived.copy()
        procedure="original search reused on identical training partition"
    chosen=audit.loc[audit.classifier_index.eq(choice)].iloc[0]
    pd.concat([archived.assign(arm="original"),audit.assign(arm="deletion")],ignore_index=True).to_csv(out/"inner_grid.csv",index=False)
    pa,pb,bundle=fit_external(data,split,fixed,"XGB",int(choice))
    joblib.dump(bundle,out/"Fixed2_Clinical.joblib",compress=3)
    obs=[];scores={}
    for sample,newp in [("train",pa),("test",pb)]:
        part=data.iloc[split[sample]]
        prev=archive_probs(folder,sample,part.Patient_ID)
        if not changed:np.testing.assert_allclose(newp,prev,rtol=0,atol=1e-7)
        obs.append(pd.DataFrame(dict(repetition=i//5+1,fold=i%5+1,sample=sample,
            patient_id=part.Patient_ID.to_numpy(),outcome=part.outcome.to_numpy(),original_p=prev,refit_p=newp)))
        scores["original_"+sample+"_auc"]=float(roc_auc_score(part.outcome,prev))
        scores["refit_"+sample+"_auc"]=float(roc_auc_score(part.outcome,newp))
    pd.concat(obs,ignore_index=True).to_csv(out/"matched_predictions.csv.gz",index=False,float_format="%.17g")
    summary=dict(repetition=i//5+1,fold=i%5+1,strategy=PAIR_C,algorithm="XGB",excluded=COOK_ID,
                 training_changed=changed,fit_procedure=procedure,original_fit_train_n=len(original["train"]),
                 matched_train_n=len(split["train"]),matched_test_n=len(split["test"]),
                 original_parameter_index=int(old["parameter_index"]),refit_parameter_index=int(choice),
                 refit_parameters=GRID["XGB"][choice],original_inner_auc=float(old["inner_auc"]),
                 refit_inner_auc=float(chosen.mean_inner_AUC),refit_inner_logloss=float(chosen.mean_inner_logloss),
                 features=list(fixed),**scores)
    for arm in ["original","refit"]:summary[arm+"_gap"]=scores[arm+"_train_auc"]-scores[arm+"_test_auc"]
    (out/"fit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return fold

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    d,fields=root_data(RUN);protocol=read_json(RUN/"01_protocol/splits.json")
    assert protocol["participant_ids"]==d.Patient_ID.tolist()
    idx=d.index[d.Patient_ID==COOK_ID].item()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=args.workers) as pool:
        work=[pool.submit(refit_fold,i,split,d,fields,idx) for i,split in enumerate(protocol["folds"])]
        for n,f in enumerate(as_completed(work),1):
            print(f"{n:02d}/50  {f.result()}",flush=True)

if __name__=="__main__":
    main()
