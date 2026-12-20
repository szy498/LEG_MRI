"""Aggregate Fixed 2 refits and reconcile the three archived 107-participant comparisons."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODULE = Path(__file__).resolve().parents[1]
RUN = MODULE.parent
STAT = RUN / "06_statistics"
RECORDS = MODULE / "Records"
sys.path[:0] = [str(RUN/"program"), str(RUN/"10_XGBoost_supplement"/"code")]
from revision_design import C, QC, FULL, PAIR_C, PAIR, CLIN, COOK_ID, read_json, foldname
from revision_statistics import stratified
from statistics_rf import resample, holm
from supplement_statistics import paired

def read(path):
    return pd.read_csv(path, float_precision="round_trip")

def save(data, name):
    data.to_csv(RECORDS/name, index=False, float_format="%.17g")

def main(formal_file):
    RECORDS.mkdir(exist_ok=True)
    ids = read_json(RUN/"01_protocol/splits.json")["participant_ids"]
    remaining = [p for p in ids if p != COOK_ID]
    means = read(STAT/"oof_mean.csv.gz").query("algorithm=='XGB' and objective=='auc'")
    reference = means.pivot(index="patient_id", columns="strategy", values="p").loc[ids]
    y = means[means.strategy.eq(PAIR_C)].set_index("patient_id").loc[ids,"outcome"].astype(int)
    all_reps = read(STAT/"repetitions.csv").query("algorithm=='XGB' and objective=='auc'").pivot(index="repetition", columns="strategy", values="auc")
    full_detail = read(STAT/"oof_detail.csv.gz").query("algorithm=='XGB' and objective=='auc' and strategy==@PAIR_C")
    full_folds = read(STAT/"outer_models.csv.gz").query("algorithm=='XGB' and objective=='auc' and strategy==@PAIR_C").sort_values(["repetition","fold"])
    master = read(STAT/"master.csv").query("algorithm=='XGB' and objective=='auc'").set_index("strategy")
    folders = [MODULE / "Outer_folds"/foldname(i) for i in range(50)]
    folds = pd.DataFrame([read_json(folder/"fit.json") for folder in folders])
    assert all(row == PAIR+CLIN for row in folds.features)
    for col in ["features","refit_parameters"]:
        folds[col] = folds[col].map(lambda item: json.dumps(item,ensure_ascii=False))
    save(folds, "outer_folds.csv")
    rows = pd.concat([read(folder/"matched_predictions.csv.gz") for folder in folders], ignore_index=True)
    put = rows[rows["sample"].eq("test")].drop(columns="sample").sort_values(["repetition","fold","patient_id"])
    archived = full_detail.set_index(["repetition","fold","patient_id"]).p
    keys = ["repetition","fold","patient_id"]
    np.testing.assert_allclose(archived.loc[pd.MultiIndex.from_frame(put[keys])], put.original_p, atol=1e-14, rtol=0)
    assert len(put)==len(remaining)*10 and (put.groupby(["patient_id","repetition"]).size()==1).all()
    save(put, "matched_OOF.csv.gz")
    averages = put.groupby("patient_id")[["original_p","refit_p"]].mean().loc[remaining]
    averages.insert(0,"outcome",y.loc[remaining])
    save(averages.reset_index(),"participant_mean_OOF.csv")
    np.testing.assert_allclose(averages.original_p,reference.loc[remaining,PAIR_C],atol=1e-14,rtol=0)
    repeat_rows = []
    for rep in range(1,11):
        repdata = put[put.repetition.eq(rep)].set_index("patient_id").loc[remaining]
        raw = full_detail[full_detail.repetition.eq(rep)]
        rr = {"repetition":rep, "full107_auc":float(roc_auc_score(raw.outcome,raw.p)),
              "full107_brier":float(np.mean((raw.outcome-raw.p)**2)), "full107_gap":float(full_folds[full_folds.repetition.eq(rep)].fold_gap.mean())}
        for arm in ["original","refit"]:
            rr[arm+"_auc"] = float(roc_auc_score(repdata.outcome,repdata[arm+"_p"]))
            rr[arm+"_brier"] = float(np.mean((repdata.outcome-repdata[arm+"_p"])**2))
            rr[arm+"_gap"] = float(folds[folds.repetition.eq(rep)][arm+"_gap"].mean())
        for metric in ["auc","brier","gap"]:
            rr["delta_"+metric] = rr["refit_"+metric] - rr["original_"+metric]
        repeat_rows.append(rr)
    reps = pd.DataFrame(repeat_rows)
    np.testing.assert_allclose(reps.full107_auc,all_reps[PAIR_C],atol=1e-14)
    save(reps,"repetition_auc.csv")
    draws107 = stratified(y.to_numpy())
    with np.load(STAT/"paired_bootstrap.npz") as archive:
        assert np.array_equal(archive["participant_ids"],ids)
        assert np.array_equal(archive["pos_idx"],draws107[2]) and np.array_equal(archive["neg_idx"],draws107[3])
    draws106 = stratified(y.loc[remaining].to_numpy())
    sample_rows = []
    for arm,truth,prob,draws,train_col,test_col in [
        ("full107",y.to_numpy(),reference[PAIR_C].to_numpy(),draws107,full_folds.train_auc,full_folds.test_auc),
        ("original",y.loc[remaining].to_numpy(),averages.original_p.to_numpy(),draws106,folds.original_train_auc,folds.original_test_auc),
        ("refit",y.loc[remaining].to_numpy(),averages.refit_p.to_numpy(),draws106,folds.refit_train_auc,folds.refit_test_auc)]:
        boot=resample(prob,truth,draws)
        row=dict(arm=arm,n=len(truth),events=int(truth.sum()),auc=float(roc_auc_score(truth,prob)),
                 brier=float(np.mean((prob-truth)**2)),
                 repeat_auc_mean=reps[arm+"_auc"].mean(),repeat_auc_sd=reps[arm+"_auc"].std(ddof=1),
                 mean_train_auc=train_col.mean(),mean_outer_test_auc=test_col.mean(),
                 mean_train_test_gap=(train_col-test_col).mean())
        for metric in ["auc","brier"]:
            row[metric+"_low"],row[metric+"_high"]=np.quantile(boot[metric],[.025,.975])
        sample_rows.append(row)
    for field in ["auc","auc_low","auc_high","brier","brier_low","brier_high","repeat_auc_mean","repeat_auc_sd","mean_train_auc","mean_outer_test_auc","mean_train_test_gap"]:
        np.testing.assert_allclose(sample_rows[0][field],master.loc[PAIR_C,field],atol=1e-12,rtol=0)
    diff=paired(averages.refit_p.to_numpy(),averages.original_p.to_numpy(),y.loc[remaining].to_numpy(),draws106)
    delta=dict(arm="paired_delta",n=len(remaining),events=int(y.loc[remaining].sum()),auc=diff["delta_auc"],
               auc_low=diff["ci_low"],auc_high=diff["ci_high"],brier=diff["delta_brier"],
               brier_low=diff["delta_brier_low"],brier_high=diff["delta_brier_high"],
               repeat_auc_mean=reps.delta_auc.mean(),repeat_auc_sd=reps.delta_auc.std(ddof=1))
    for field in ["mean_train_auc","mean_outer_test_auc","mean_train_test_gap"]:
        delta[field]=sample_rows[-1][field]-sample_rows[-2][field]
    summary=pd.DataFrame(sample_rows+[delta])
    save(summary,"sensitivity_summary.csv")
    family = read(formal_file)
    assert len(family)==6 and (family.family_size==6).all()
    np.testing.assert_allclose(holm(family.raw_p.to_numpy()),family.holm_p,atol=1e-12,rtol=0)
    models={PAIR_C:"XGB_FIXED2_C_AUC_OPT",C:"XGB_C_AUC_OPT",QC:"XGB_QC_AUC_OPT",FULL:"XGB_QRC_AUC_OPT"}
    selected=[]
    for strategy,ref in [(PAIR_C,C),(FULL,PAIR_C),(PAIR_C,QC)]:
        a=reference[strategy].to_numpy()
        b=reference[ref].to_numpy()
        stat=paired(a,b,y.to_numpy(),draws107)
        old=family[(family.model==models[strategy]) & (family.reference==models[ref])].iloc[0]
        for fld in stat:
            np.testing.assert_allclose(stat[fld],old[fld],atol=1e-12,rtol=0)
        rd=(all_reps[strategy]-all_reps[ref]).to_numpy()
        np.testing.assert_allclose(rd,[old[f"repeat_{r:02d}"] for r in range(1,11)],atol=1e-12,rtol=0)
        selected.append(dict(model_strategy=strategy,reference_strategy=ref,**old.to_dict(),
                             model_mean_inputs=master.loc[strategy,"mean_inputs"],reference_mean_inputs=master.loc[ref,"mean_inputs"]))
    pairdf=pd.DataFrame(selected)
    save(pairdf,"paired_contrasts.csv")
    meta=dict(run=RUN.name,case=COOK_ID,n_full=len(ids),n_matched=len(remaining),outer_folds=len(folds),
        training_changed_folds=int(folds.training_changed.sum()),unchanged_training_folds=int((~folds.training_changed).sum()),
        classifier_index_changed_folds=int((folds.original_parameter_index!=folds.refit_parameter_index).sum()),
        repeats=10,inner_splits=10,bootstrap_draws=5000,bootstrap_seed=20261128,holm_family_size=6,features=PAIR+CLIN,
        pairwise_source=formal_file.name,formal_sheet="Revision_six",mean_inputs={s:float(master.loc[s,"mean_inputs"]) for s in models})
    (RECORDS/"analysis_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(summary.to_string(index=False));print(reps.to_string(index=False));print(json.dumps(meta,ensure_ascii=False));print(pairdf[["model","reference","delta_auc","raw_p","holm_p","delta_brier"]].to_string(index=False))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-family", required=True, type=Path)
    main(parser.parse_args().paired_family)
