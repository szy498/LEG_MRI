"""Eight manuscript-linked workbooks; reuse the workstation's streaming Excel exporter for fold-level data."""
from revision_design import *
from delivery_labels import INPUT_NAMES, model_ranking, strategy_label
import xlsxwriter
from collections import OrderedDict

GUIDE={'MASTER_MODEL_PERFORMANCE':'RF seven 为正文 Table 2。Overall ranking 按受试者平均 OOF AUC 汇总全部模型配置，同 AUC 并列。其余工作表提供补充 Table S6、筛选路线和敏感性分析。',
'REPEATED_CV_PERFORMANCE':'十次完整重复的样本外表现及其分布。每次重复均覆盖整个队列。',
'OUTER_FOLD_PERFORMANCE':'50 个外层折的训练与测试 AUC、差距及每折人数。',
'PAIRWISE_STATISTICAL_COMPARISONS':'配对差值为前者减参照。双侧 DeLong P；5,000 次分层按人配对重抽的百分位置信区间；Holm 在各家族内校正。',
'FEATURE_SELECTION_SUMMARY':'全部候选含零次入选、各训练分区筛选阶段及 Jaccard。逐个特征对和全部内层筛选记录可追溯至保存的原始分区。',
'OOF_PREDICTIONS':'每名受试者每个模型在每次重复恰有一个 OOF 概率。十次概率的均值用于主要性能与配对统计。',
'MODEL_CONFIGURATIONS':'外层最终模型、实际输入、超参数、运行来源和仅用内层结果确定最终简约及整体 RF 的记录。',
'MODEL_INTERPRETABILITY':'RF 的留出 SHAP、排名和置换重要性。列出每人预测贡献及五十折分布。'}
def at(root,s):return pd.read_csv(root/'06_statistics'/s,dtype={'patient_id':str})
def ordered(df):
    return pd.concat([df[df.strategy==s] for s in CORE],ignore_index=True)

def display_names(frame):
    """Format strategy fields in the deliverable; working tables retain their model keys."""
    frame=frame.rename(columns={c:INPUT_NAMES[c] for c in frame if c in INPUT_NAMES},copy=False)
    fields=('strategy','core_input','model','reference','updated','selected_strategy','chosen_route','row_minus_column')
    for col in fields:
        if col in frame:
            values=frame[col].dropna().unique()
            labels={s:strategy_label(s) if isinstance(s,str) else s for s in values}
            if any(key!=value for key,value in labels.items()):
                frame[col]=frame[col].map(labels)
    return frame

def worksheet_parts(sheets):
    capacity=1048575
    for name,frame in sheets.items():
        if len(frame)<=capacity:
            yield name,frame
        else:
            for part,start in enumerate(range(0,len(frame),capacity),1):
                suffix=f' {part}'
                yield name[:31-len(suffix)]+suffix,frame.iloc[start:start+capacity]
def export_book(dest,key,sheets,for_artifact=False):
    sheets={name:display_names(df) for name,df in sheets.items()}
    if for_artifact:
        # Compact tables can also be authored with the desktop's native spreadsheet library.
        pkg=dest.parent/'09_review'/'spreadsheet_data';pkg.mkdir(parents=True,exist_ok=True)
        values={t:{'head':list(g.columns),'rows':json.loads(g.to_json(orient='values',force_ascii=False,double_precision=15))} for t,g in sheets.items()}
        (pkg/(key+'.json')).write_text(json.dumps({'note':GUIDE[key],'tables':values},ensure_ascii=False,allow_nan=False),'utf-8')
    path=dest/(key+'.xlsx')
    with xlsxwriter.Workbook(path,{'constant_memory':True,'strings_to_urls':False,'strings_to_formulas':False}) as book:
        hdr=book.add_format({'font_name':'Calibri','bold':True,'font_color':'white','bg_color':'#20596C','valign':'vcenter','text_wrap':True})
        num=book.add_format({'font_name':'Times New Roman','num_format':'0.0000','font_size':11})
        integer=book.add_format({'font_name':'Times New Roman','num_format':'0','font_size':11})
        string=book.add_format({'font_name':'Calibri','font_size':11})
        green=book.add_format({'bg_color':'#D5EFE5','font_color':'#155C56'})
        intro=book.add_worksheet('阅读索引');intro.set_column(0,0,30);intro.set_column(1,1,102);intro.write_row(0,0,['工作表','内容'],hdr);intro.write(1,0,key);intro.write(1,1,GUIDE[key]);intro.freeze_panes(1,0)
        meta=read_json(dest.parent/'run.json')
        intro.write(2,0,'批次与运行');intro.write(2,1,' / '.join([meta['batch'],meta['feature_version'],meta['protocol_version'],dest.parent.name]))
        for j,(name,df) in enumerate(worksheet_parts(sheets),3):
            intro.write_url(j,0,"internal:'"+name+"'!A1",string=name);intro.write(j,1,f'{len(df):,} rows')
            sh=book.add_worksheet(name);sh.freeze_panes(1,min(2,len(df.columns)-1));sh.write_row(0,0,list(df.columns),hdr);sh.set_row(0,33)
            for k,c in enumerate(df):
                col=df[c];numeric=pd.api.types.is_numeric_dtype(col);width=max(13,min(37,len(c)+3))
                if not numeric and col.notna().any():width=max(width,min(67,int(col.dropna().head(120).astype(str).str.len().max())+2))
                sh.set_column(k,k,width,integer if pd.api.types.is_integer_dtype(col) else num if numeric else string)
            for ix,vals in enumerate(df.itertuples(index=False,name=None),1):
                sh.write_row(ix,0,[None if pd.isna(x) or (isinstance(x,float) and not np.isfinite(x)) else x for x in vals])
            sh.autofilter(0,0,len(df),len(df.columns)-1)
            if 'holm_p' in df and len(df):col=df.columns.get_loc('holm_p');sh.conditional_format(1,col,len(df),col,{'type':'cell','criteria':'<','value':.05,'format':green})
    print(key,len(sheets),'sheets',flush=True)
def write_all(root):
    root=Path(root);out=root/'08_delivery';out.mkdir(exist_ok=True);rd=lambda f:at(root,f)
    master=rd('master.csv')
    master['selection_route']=[strategy_route(a,s) for a,s in zip(master.algorithm,master.strategy)]
    master['core_input']=master.strategy.str.split(' | ',regex=False).str[0]
    status=read_json(root/'07_influence_refit/status.json')
    def refit_sheets(name,file):
        return {name:rd(file)} if status['applicable'] else {}
    priority=['algorithm','strategy','objective','n','events','auc','auc_low','auc_high','repeat_auc_mean','repeat_auc_sd','accuracy','sensitivity','specificity','balanced_accuracy','brier','logloss','calibration_intercept','calibration_slope','mean_train_auc','mean_train_test_gap','mean_inputs','mean_Q','mean_R']
    master=master[priority+[c for c in master if c not in priority]]
    ranking=model_ranking(master)
    csv(ranking,root/'06_statistics/model_performance_ranking.csv')
    sheet={'RF seven':ordered(master[(master.algorithm=='RF')&(master.objective=='auc')]),'Overall ranking':ranking}
    sheet.update({a+' seven':ordered(master[(master.algorithm==a)&(master.objective=='auc')]) for a in ['LR','XGB']})
    meta=read_json(root/'run.json')
    settings=read_json(root/'01_protocol/search.json')
    sheet['Run protocol']=pd.DataFrame([dict(protocol=settings['version'],batch=meta['batch'],feature_version=meta['feature_version'],
        cv_seed_mode=settings.get('cv_seeds',PLAN_CV_SEEDS)['mode'],outer_cv_seed=settings['outer'][2],
        inner_cv_seed=settings['inner'][2],quantitative_inner_cv_seed=settings['anchor_inner'][2],
        model_seed=settings['seed_model'],bootstrap_seed=settings['seed_bootstrap'],
        participants=int(master.n.iloc[0]),main_comparison=strategy_label(FULL)+' vs '+strategy_label(QC),parallel_comparison=strategy_label(RC)+' vs '+strategy_label(QC),
        radiomics='shape, first-order and GLCM within-family top two added to the global candidates',full_protocol='01_protocol/PLAN.txt')])
    sheet['Phenotypes']=master[master.strategy.isin(COMPACT_INPUTS+[COMPACT,PAIR_I,OVERALL])];sheet['HbA1c']=master[master.strategy.isin([HBC,HBQ,HBF,HBP,HBN])]
    xgb=master.query("algorithm=='XGB' and objective=='auc'")
    sheet['XGB guided comparator']=pd.concat([xgb[xgb.strategy==(guided(s) if s in R_GROUPS else s)].assign(core_input=s,selection_route='RF-guided' if s in R_GROUPS else 'Shared baseline') for s in CORE])
    sheet['HbA1c observed']=rd('hba1c_marker.csv');sheet['Cook refit status']=rd('refit_status.csv')
    sheet.update(refit_sheets('Cook refit performance','refit_summary.csv'));sheet['Nomination ablation']=rd('nomination_ablation.csv')
    sheet['All models']=master;export_book(out,'MASTER_MODEL_PERFORMANCE',sheet,True)
    reps=rd('repetitions.csv');export_book(out,'REPEATED_CV_PERFORMANCE',{'Ten repetitions':reps,'Distributions':rd('repeat_distributions.csv'),**refit_sheets('Cook refit repetitions','refit_repetitions.csv')})
    models=rd('outer_models.csv.gz');columns=['algorithm','strategy','objective','repetition','fold','n_test','events_test','train_auc','test_auc','fold_gap','test_accuracy','test_sensitivity','test_specificity','test_brier','test_logloss','nQ','nR','n_total']
    outer=models[columns].copy();outer['train_n']=int(master.n.iloc[0])-outer.n_test
    gap=outer.groupby(['algorithm','strategy','objective']).fold_gap.agg(['mean','std','median','min','max',lambda a:a.quantile(.25),lambda a:a.quantile(.75)]).reset_index()
    gap=gap.rename(columns={'<lambda_0>':'q1','<lambda_1>':'q3'})
    export_book(out,'OUTER_FOLD_PERFORMANCE',{'Outer folds':outer,'Fold gap distribution':gap,**refit_sheets('Cook refit folds','refit_outer.csv.gz')})
    cmp=rd('paired.csv');pairs={'Core 21':cmp[cmp.family=='Core strategies'],'7x7 delta AUC':rd('matrix_delta_auc.csv'),'7x7 Holm P':rd('matrix_holm_p.csv'),'7x7 raw P':rd('matrix_raw_p.csv'),
           'Phenotype comparisons':cmp[cmp.family=='Parsimonious phenotypes'],'Selection comparisons':cmp[cmp.family=='Selection routes'],'HbA1c comparisons':cmp[cmp.family=='HbA1c clinical reference']}
    pairs={'Two clinical questions':rd('radiomics_focus.csv'),'Paired by repetition':rd('radiomics_focus_repetitions.csv'),**pairs}
    for name,family in [('Final RF vs clinical','Final RF vs clinical'),('XGB vs RF','XGB vs RF'),('XGB incremental','XGB incremental')]:pairs[name]=cmp[cmp.family==family]
    pairs['All contrasts by repetition']=rd('all_paired_repetitions.csv')
    export_book(out,'PAIRWISE_STATISTICAL_COMPARISONS',pairs,True)
    export_book(out,'FEATURE_SELECTION_SUMMARY',{'Three family nominations':rd('three_family_nominations.csv'),'Winning R rules':rd('radiomics_winning_rules.csv'),
           'Sphericity and wins':rd('sphericity_summary.csv'),'Sphericity outer folds':rd('sphericity_folds.csv'),'Nomination ablation':rd('nomination_ablation.csv'),
           **refit_sheets('Cook refit frequencies','refit_feature_frequency.csv.gz'),
           'Fixed Q by partition':rd('fixed_quantitative_by_partition.csv.gz'),'Frequency including zero':rd('feature_frequency.csv.gz'),'Selection stages':rd('selection_stage_counts.csv.gz'),
           'Final counts by fold':models[['algorithm','strategy','objective','repetition','fold','nQ','nR','n_total']],'Jaccard':rd('jaccard.csv'),'Feature counts':rd('feature_counts.csv'),'Phenotype frequency':rd('panel_frequency.csv'),
           'Feature dictionary':pd.read_csv(root/'02_data/feature_dictionary.csv'),'Subsampling frequencies':rd('subsample_retention_all_partitions.csv.gz'),
           'Outer LASSO':rd('outer_LASSO_coefficients.csv.gz'),'Outer OOB ranking':rd('outer_OOB.csv.gz'),'Correlation removal':rd('outer_correlation_removed.csv.gz'),
           'Cross and within domain pairs':rd('outer_high_correlations.csv.gz'),'Grouped OOB':rd('outer_grouped_OOB_permutation.csv.gz')})
    export_book(out,'OOF_PREDICTIONS',{'Participant averages':rd('oof_mean.csv.gz'),'Each held-out prediction':rd('oof_detail.csv.gz'),'Leave-one-person influence':rd('participant_influence.csv.gz'),
                'Measured HbA1c':rd('hba1c_marker_values.csv'),**refit_sheets('Cook refit OOF','refit_oof.csv.gz')})
    cfg=models[['algorithm','strategy','selection_route','objective','repetition','fold','chosen_route','rule','parameter_index','parameters','features','nQ','nR','n_total','inner_auc','inner_logloss','origin','model_id']].copy()
    cfg['model_location']=[str(Path(root.name)/'04_models'/foldname((r.repetition-1)*5+r.fold-1)/r.algorithm/(r.model_id+'.joblib')) for r in cfg.itertuples()]
    route=cfg.groupby(['algorithm','strategy','objective','chosen_route']).size().rename('fold_count').reset_index()
    export_book(out,'MODEL_CONFIGURATIONS',{'Outer configurations':cfg,'Route frequencies':route,'Inner RF decisions':rd('inner_RF_decisions.csv'),
           'RF 23 configurations':pd.DataFrame(RF_GRID).rename_axis('index').reset_index(),'Inner RF grid sensitivity':rd('RF_grid_summary.csv'),'LR parameters':pd.DataFrame(LR_GRID),'XGB parameters':pd.DataFrame(XGB_GRID).rename_axis('index').reset_index(),
           'XGB inner screening':rd('xgb_inner_screening.csv.gz')})
    export_book(out,'MODEL_INTERPRETABILITY',{'SHAP rank stability':rd('rank_stability.csv.gz'),'Rank agreement':rd('shap_top3_agreement.csv'),'Domain contributions':rd('domain_summary.csv'),
           'Each fold domains':rd('domain_by_fold.csv.gz'),'Each fold importance':rd('heldout_importance.csv.gz'),'Ten permutations':rd('permutation_ten_per_fold.csv.gz'),
           'Patient mean SHAP':rd('patient_SHAP_mean.csv.gz'),'Raw held-out SHAP':rd('heldout_SHAP_all.csv.gz'),'SHAP reconstruction':rd('SHAP_additivity.csv.gz')})
if __name__=='__main__':write_all(sys.argv[1])
