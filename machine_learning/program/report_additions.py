"""Word tables for the clinical comparisons, independent XGBoost, selection and case refitting."""
from revision_design import *
from revision_report import pg,tb,tx,cap,heading,ci,reps,f,prob
from delivery_labels import strategy_label

def add_sections(d,t,en=False):
    def tr(zh,english):return english if en else zh
    legend=tr('Clinical 表示年龄、性别和 BMI。','Clinical contains age, sex and body mass index.')
    def pair(x,low,high):return f'{x:+.4f} ({low:+.4f}, {high:+.4f})'
    def pair_table(family):
        g=t.comparisons[t.comparisons.family==family]
        rows=[]
        same_inputs=family=='XGB vs RF'
        for r in g.itertuples():
            labels=[strategy_label(r.model)]
            if not same_inputs:
                labels.append(strategy_label(r.reference))
                if family=='Final RF vs clinical':
                    labels[0]+=' (RF)';labels[1]+=' ('+r.reference_algorithm+')'
            rows.append(labels+[pair(r.delta_auc,r.ci_low,r.ci_high),prob(r.raw_p),prob(r.holm_p),
                                pair(r.delta_brier,r.delta_brier_low,r.delta_brier_high),f'{r.better}/{r.tied}/{r.worse}'])
        heads=[tr('相同输入','Matched input')] if same_inputs else [tr('模型','Model'),tr('参照','Reference')]
        widths=[2.38,2.36,.87,.83,2.43,1.07] if same_inputs else [2.27,1.78,1.95,.72,.70,1.97,.66]
        tb(d,heads+['ΔAUC (95% CI)','DeLong P','Holm P','ΔBrier (95% CI)',tr('高/同/低','W/T/L')],rows,widths,9.8,45)
        return g
    def perf(alg,s):return t.master.loc[alg,s,'auc']
    pg(d,tr('自主 XGBoost 与同输入随机森林','Independent XGBoost and RF with matched input strategies'))
    pair_table('XGB vs RF')
    cap(d,legend+' '+tr('差值为 XGBoost 减 RF。末列为十次重复的 AUC 较高、相同及较低次数。','Differences are XGBoost minus RF. W/T/L counts the ten complete repetitions with higher, equal or lower XGBoost AUC.'))
    heading(d,tr('同一影像候选池的两条 XGBoost 路线','Two XGBoost routes using the same radiomic candidates'))
    rows=[]
    for s in (R,QR,RC,FULL):
        x=perf('XGB',s);g=perf('XGB',guided(s))
        rows.append([strategy_label(s),ci(x),ci(g),f(x.brier)+' / '+f(g.brier),f'{x.mean_R:.1f} / {g.mean_R:.1f}'])
    tb(d,[tr('输入','Inputs'),tr('自主 AUC（95% CI）','Independent AUC (95% CI)'),tr('RF 引导 AUC（95% CI）','RF-guided AUC (95% CI)'),
          tr('Brier 自主 / 引导','Brier, independent / guided'),tr('平均 R 数 自主 / 引导','Mean R count, independent / guided')],rows,[2.42,2.06,2.05,1.82,1.85],10,48)
    z=t.comparisons.query("family=='XGB vs RF'");n=int(z.holm_significant.sum())
    tx(d,tr(f'相同输入策略的七项比较中，{n} 项达到家族校正后的 0.05 标准。两种算法各自完成筛选和调参。',f'{n} of the seven algorithm contrasts met the family-adjusted 0.05 criterion. Each main algorithm selected and tuned its own procedure.'))
    pg(d,tr('最终 RF 对临床及 XGBoost 的影像增量','Final RF candidates versus clinical baselines and XGBoost imaging contrasts'))
    pair_table('Final RF vs clinical')
    fc=t.comparisons[t.comparisons.family=='Final RF vs clinical'];passed=fc[fc.holm_significant]
    labels=', '.join(f'{strategy_label(r.model)} RF / Clinical {r.reference_algorithm}' for r in passed.itertuples())
    if len(passed):
        tx(d,tr(f'五项中达到 Holm 校正标准的比较为 {labels}。',f'Comparisons meeting the family-adjusted criterion were {labels}.'))
    else:
        tx(d,tr('五项比较的家族校正 P 值均大于或等于 0.05。','All five family-adjusted P values were at least 0.05.'))
    cap(d,tr('整体 RF 在训练内也可选择纯影像策略。整体对临床、以及跨算法的差异评价完整模型性能；简约或嵌套双表型 RF 与临床 RF 的比较评价相同临床输入上加入表型的增量。',
        'The overall RF can select an imaging-only strategy. Overall and cross-algorithm contrasts compare modeling procedures. The parsimonious or nested-pair RF versus clinical RF contrast evaluates the added phenotypes with the same clinical predictors.'))
    heading(d,tr('XGBoost 内部五项预设比较','Five prespecified within-XGBoost comparisons'))
    pair_table('XGB incremental')
    rr=t.comparisons.query("family=='XGB incremental'");z=rr[(rr.model==FULL)&(rr.reference==QC)].iloc[0]
    tx(d,tr(f'自主 XGBoost 加入影像组学后的 ΔAUC 为 {z.delta_auc:+.4f}，Holm P={prob(z.holm_p)}。RC 对 QC 比较两种影像各加相同临床变量的性能。',
            f'Adding radiomics in independent XGBoost yielded ΔAUC {z.delta_auc:+.4f} (Holm P={prob(z.holm_p)}). RC versus QC compares the two imaging domains with identical clinical predictors.'))
    pg(d,tr('实测 HbA1c 与加入影像后的表现','Measured HbA1c and the added contribution of imaging'))
    marker=t.read('hba1c_marker.csv').iloc[0]
    marker_auc=ci(marker) if pd.notna(marker.auc) else tr('实测样本未同时覆盖两类结局','not estimable because both outcome classes were not observed')
    tx(d,tr(f'HbA1c 连续实测值共 {int(marker.n)} 人（阳性 {int(marker.events)}，缺失 {int(marker.missing)}），单指标 AUC（95% CI）为 {marker_auc}。',
            f'Continuous HbA1c was available for {int(marker.n)} participants with {int(marker.events)} events. There were {int(marker.missing)} missing measurements. Its descriptive AUC (95% CI) was {marker_auc}.'))
    rows=[]
    for a,s in [('RF',HBC),('RF',HBN),('XGB',HBC),('XGB',HBF)]:
        z=perf(a,s);rows.append([('XGBoost' if a=='XGB' else a)+' '+strategy_label(s),ci(z),reps(z),f(z.brier),f(z.calibration_intercept),f(z.calibration_slope)])
    tb(d,[tr('模型','Model'),'AUC (95% CI)',tr('十次 AUC 均值 ± SD','Ten repeats, mean ± SD'),'Brier',tr('校准截距','Intercept'),tr('校准斜率','Slope')],rows,[2.8,2.18,1.85,.88,1.11,1.18],10,48)
    g=t.comparisons[t.comparisons.family=='HbA1c clinical reference']
    for a,s in [('RF',HBN),('XGB',HBF)]:
        z=g[(g.algorithm==a)&(g.model==s)].iloc[0]
        tx(d,f'{a} {strategy_label(s)} − {strategy_label(HBC)}, ΔAUC {pair(z.delta_auc,z.ci_low,z.ci_high)}, Holm P={prob(z.holm_p)}, ΔBrier {pair(z.delta_brier,z.delta_brier_low,z.delta_brier_high)}.')
    curve=t.read('dca.csv').query("algorithm=='XGB' and objective=='auc'").pivot(index='threshold',columns='strategy',values='net_benefit')
    rows=[[f'{h:.0%}',f(curve.loc[h,HBC]),f(curve.loc[h,HBF]),f'{curve.loc[h,HBF]-curve.loc[h,HBC]:+.3f}'] for h in [.2,.35,.5]]
    tb(d,[tr('阈值','Threshold'),'XGBoost '+strategy_label(HBC),'XGBoost '+strategy_label(HBF),tr('净获益差','Net benefit difference')],rows,[1.32,2.75,3.64,2.30],10,46)
    cap(d,tr('两项新增推断与原有四项在同一 HbA1c 家族内校正。XGB_HbA1c 图显示完整阈值范围。','The two new comparisons share Holm adjustment with the four preceding HbA1c contrasts. XGB_HbA1c shows the full threshold range.'))
    new_hb=g[((g.algorithm=='RF')&(g.model==HBN))|((g.algorithm=='XGB')&(g.model==HBF))]
    auc_n=int(new_hb.holm_significant.sum());brier_n=int((new_hb.delta_brier_high<0).sum())
    tx(d,tr(f'两项加入影像的比较中，{auc_n} 项 AUC 差异达到家族校正标准，{brier_n} 项的 ΔBrier 逐项 95% 区间完全低于零。后者衡量预测概率误差的下降。',
            f'Of the two imaging additions, {auc_n} AUC contrasts met the family-adjusted criterion. For {brier_n}, the individual 95% interval for the Brier difference lay entirely below zero, indicating lower probability error.'))
    pg(d,tr('原稿高影响个体删除后重新建模','Model refitting after exclusion of the original influential participant'))
    st=read_json(t.root/'07_influence_refit/status.json')
    if not st['applicable']:
        tx(d,tr(f'原稿预先指定的 {COOK_ID} 未出现在本批次。此项不适用，主分析队列为 {t.n} 人。',f'The prespecified participant {COOK_ID} was absent. This analysis was inapplicable. The main cohort comprised {t.n} participants.'))
    else:
        g=t.read('refit_summary.csv')
        tx(d,tr(f'主分析使用完整 {t.n} 人。下表两臂均在相同的 {st["comparison_n"]} 人上评价。第一臂保留原模型；第二臂在删除 {COOK_ID} 后重做训练内筛选、选参和拟合，沿用原来的外层和内层分区。',
                 f'The primary cohort contained {t.n} participants. Both columns evaluate the same remaining {st["comparison_n"]} participants. The first uses the original models. In the second, exclusion of {COOK_ID} preceded feature selection, tuning and fitting on the corresponding original splits.'))
        rows=[[strategy_label(r.strategy),f(r.before_auc)+' / '+f(r.after_auc),pair(r.delta_auc,r.ci_low,r.ci_high),f(r.before_brier)+' / '+f(r.after_brier),f(r.before_gap)+' / '+f(r.after_gap)] for r in g.itertuples()]
        tb(d,[tr('策略','Strategy'),tr('AUC 原 / 重拟合','AUC original / refit'),'ΔAUC (95% CI)',tr('Brier 原 / 重拟合','Brier original / refit'),tr('训练－测试差 原 / 重拟合','AUC gap original / refit')],rows,[2.47,1.69,2.29,1.8,1.85],10,55)
        rf=t.read('refit_feature_frequency.csv.gz');rows=[]
        for s in (QC,FULL,COMPACT):
            v=rf[rf.strategy==s].pivot(index='feature',columns='analysis',values='selected_folds')
            v['abs_change']=(v.removed_refit-v.full_training).abs()
            common=v.sort_values(['abs_change','removed_refit'],ascending=False);changed=common[common.abs_change>0].head(3)
            detail='; '.join(f'{feat} ({int(row.full_training)} → {int(row.removed_refit)})' for feat,row in changed.iterrows()) or tr('入选折数相同','Identical selection counts')
            rows.append([strategy_label(s),detail])
        tb(d,[tr('策略','Strategy'),tr('入选折数变化最大的测量（原 → 重拟合，50 折）','Measurements with largest changes in selection count (original → refit, 50 folds)')],rows,[2.47,7.64],10,55)
        maxdiff=g.delta_auc.abs().max()
        tx(d,tr(f'三种策略的 AUC 绝对变化最大为 {maxdiff:.4f}。逐次 AUC 在 Cook refit repetitions，各折训练与测试及全部特征频率分别在 Cook refit folds 与 Cook refit frequencies。',f'The largest absolute AUC change among the three procedures was {maxdiff:.4f}. Cook refit repetitions, Cook refit folds and Cook refit frequencies give repeat performance, fold estimates and all selection counts.'))
    pg(d,tr('球形度入选与三类提名消融','Sphericity selection and ablation of the three family nominations'))
    detail=t.read('sphericity_summary.csv');rows=[]
    for alg in ('RF','XGB'):
        for s in [RC,FULL]:
            r=detail[(detail.algorithm==alg)&(detail.strategy==s)&(detail.objective=='auc')].iloc[0]
            rows.append([('XGBoost' if alg=='XGB' else alg)+' '+strategy_label(s),int(r.muscle),int(r.imat),int(r.both),int(r.exact_pair),int(r.zero_R),f'{int(r.shape_win)}/{int(r.firstorder_win)}/{int(r.glcm_win)}'])
    tb(d,[tr('模型','Model'),tr('肌肉','Muscle'),'IMAT',tr('共同','Both'),tr('恰好两项','Exact pair'),tr('零 R','Zero R'),tr('形态 / 一阶 / GLCM 胜出','Wins by family (shape / first order / GLCM)')],rows,[2.86,.80,.75,.83,1.04,.82,2.88],10,50)
    cap(d,tr('各项为 50 个外层折中的次数。全表含每种含 R 的输入与路线。共同入选折的测试表现仅作条件性描述。','Counts refer to 50 outer folds. The workbook covers every radiomic input and route. Performance restricted to joint-selection folds is descriptive.'))
    data=t.read('nomination_ablation.csv');rows=[]
    for r in data.itertuples():
        rows.append([strategy_label(r.strategy),f(r.original_auc)+' / '+f(r.updated_auc),pair(r.delta_auc,r.ci_low,r.ci_high),f'{r.delta_brier:+.4f}',
            f'{r.original_mean_R:.1f} / {r.updated_mean_R:.1f}',f(r.original_R_jaccard)+' / '+f(r.updated_R_jaccard)])
    tb(d,[tr('RF 输入','RF input'),tr('AUC 原 / 新','AUC base / new'),'ΔAUC (95% CI)','ΔBrier',tr('平均 R 数 原 / 新','Mean R base / new'),tr('R Jaccard 原 / 新','R Jaccard base / new')],rows,[2.34,1.67,2.20,.93,1.46,1.51],9.8,55)
    cap(d,tr('消融两臂共有 LASSO 和全域 OOB，新臂增加三类提名。两臂使用相同定量基准和 23 组 RF 参数。主分析另允许显式零项。逐折输入与概率在相同批次的模型和 OOF 文件中。','Both ablation arms include LASSO and global OOB rules. The expanded arm adds the three family nominations. Both share the same Q baseline and 23 RF configurations. The primary analysis additionally allows an explicit empty proposal. Fold inputs and predictions are retained.'))
    lean=int((data.delta_mean_R<0).sum());stable=int((data.delta_R_jaccard>0).sum())
    cross=int(((data.ci_low<=0)&(data.ci_high>=0)).sum())
    tx(d,tr(f'两组消融中，加入提名后有 {lean} 组平均使用更少影像组学特征，{stable} 组的跨折特征重合度提高。{cross} 组 ΔAUC 的区间包含零。',
            f'After adding nominations, {lean} of two strategies used fewer radiomic inputs on average and {stable} showed greater between-fold feature overlap. The AUC difference interval included zero in {cross} of two strategies.'))
