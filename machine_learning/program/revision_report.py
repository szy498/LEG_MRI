"""Editable, clinician-facing Word result book and manuscript mapping."""
from revision_design import *
from word_layout import Document,Inches,Pt,RGBColor,WD_ORIENT,WD_ALIGN_PARAGRAPH,OxmlElement,qn,font,paragraph,heading,table
from collections import Counter
from delivery_labels import model_ranking, strategy_label

TRA={'IMAT_to_Muscle_Ratio_pct':'IMAT/肌肉','IMAT_pct_Tissue':'IMAT/总软组织','SMFF_25perc':'肌肉脂肪分数 P25','SMFF_median':'肌肉脂肪分数中位数','SMFF_std':'肌肉脂肪分数标准差',
     'Subcutaneous_pct_Tissue':'皮下脂肪/总软组织','Muscle_pct_Tissue':'肌肉/总软组织'}
def f(x):return '—' if pd.isna(x) else f'{x:.3f}'
def prob(x):return '<0.001' if x<.001 else f'{x:.3f}'
def ci(r):return f'{r.auc:.3f} ({r.auc_low:.3f}–{r.auc_high:.3f})'
def reps(r):return f'{r.repeat_auc_mean:.3f} ± {r.repeat_auc_sd:.3f}'
def delta(r,digits=3):return f'{r.delta_auc:+.{digits}f} ({r.ci_low:+.{digits}f}, {r.ci_high:+.{digits}f})'
def clean_title(d):
    for obj in [d.element,d.styles.element]:
        for b in list(obj.xpath('.//w:pBdr')):b.getparent().remove(b)
def document(title,footer):
    d=Document();sec=d.sections[0];sec.orientation=WD_ORIENT.LANDSCAPE;sec.page_width=Inches(11.69);sec.page_height=Inches(8.27)
    sec.left_margin=sec.right_margin=Inches(.69);sec.top_margin=Inches(.46);sec.bottom_margin=Inches(.54);sec.footer_distance=Inches(.2)
    for name in ['Normal','Title','Heading 1']:
        st=d.styles[name];st.font.name='Times New Roman';st.paragraph_format.space_before=Pt(0)
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT;font(foot.add_run(footer+'     |     '),9)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
    d.core_properties.title=title;paragraph(d,title,21,False,'Title');return d
def tb(d,heads,rows,widths,sz=10.4,pad=58):return table(d,heads,rows,widths,sz,pad)
def tx(d,t):return paragraph(d,t,11)
def cap(d,t):return paragraph(d,t,10)
def pg(d,t):return heading(d,t,page=True)


def ranking_link(paragraph, text):
    link=OxmlElement('w:hyperlink');link.set(qn('w:anchor'),'ModelRanking')
    run=paragraph.add_run('  '+text);font(run,10)
    run.underline=True
    run.font.color.rgb=RGBColor.from_string('045796')
    link.append(run._r);paragraph._p.append(link)


def add_ranking(d,t,en=False):
    title=pg(d,'Overall model performance ranking' if en else '全部模型效果排行')
    start=OxmlElement('w:bookmarkStart');start.set(qn('w:id'),'1');start.set(qn('w:name'),'ModelRanking')
    end=OxmlElement('w:bookmarkEnd');end.set(qn('w:id'),'1')
    title._p.insert(1,start);title._p.append(end)
    ranked=model_ranking(t.master.reset_index())
    total=len(ranked)
    tx(d,(f'{total} model configurations were evaluated on the same {t.n} participants. Rank follows AUC from each participant’s averaged out-of-fold probabilities. Equal empirical AUCs share the same rank and appear in ascending Brier order.'
          if en else f'共 {total} 个模型配置，均在同一批 {t.n} 名受试者上评价。按每人十次折外预测概率的均值计算 AUC，由高到低排列。实际 AUC 相同的配置并列，组内按 Brier 从小到大展示。'))
    cap(d,('Clinical includes age, sex and BMI. The fixed pair comprises IMAT-to-muscle ratio and SMFF P25. The rule and inner tuning objective identify each configuration. Measured HbA1c and the case-deletion analysis are reported in their own sections.'
           if en else 'Clinical 含年龄、性别及 BMI。固定双表型为 IMAT/肌肉比值与 SMFF P25。筛选路线与内层选优指标共同标识每个配置。HbA1c 实测值和删除个体的结果见各自专题表。'))
    head=(['Rank','Algorithm','Input strategy','Panel rule /\ninner objective','OOF AUC\n(95% CI)','Repeat AUC\nmean ± SD','Acc.','Sens.','Spec.','Brier','Cal. slope']
          if en else ['名次','算法','输入策略','筛选路线 /\n内层指标','OOF AUC\n（95% CI）','十次 AUC\n均值 ± SD','准确率','敏感度','特异度','Brier','校准斜率'])
    rows=[]
    for r in ranked.itertuples():
        rows.append([r.rank,r.algorithm,r.input_strategy,r.panel_route+'\n'+r.inner_objective,
                     f'{r.auc:.4f} ({r.auc_low:.3f}–{r.auc_high:.3f})',reps(r),f(r.accuracy),f(r.sensitivity),f(r.specificity),f(r.brier),f(r.calibration_slope)])
    ranking_table=tb(d,head,rows,[.51,.75,2.48,1.15,1.39,1.01,.59,.59,.59,.55,.66],9.5,28)
    for row in ranking_table.rows:
        row.cells[2].paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.LEFT
    tail=d.add_paragraph()
    tail.paragraph_format.space_after=Pt(0);tail.paragraph_format.space_before=Pt(0)
    tail.paragraph_format.line_spacing=Pt(1);tail.add_run().font.size=Pt(1)

class Tables:
    def __init__(self,root):
        self.root=Path(root);p=self.root/'06_statistics'
        self.read=lambda name:pd.read_csv(p/name)
        self.master=self.read('master.csv').set_index(['algorithm','strategy','objective'])
        self.comparisons=self.read('paired.csv')
        self.cc=self.comparisons.query("algorithm=='RF' and reference_algorithm=='RF'").set_index(['model','reference'])
        self.folds=self.read('outer_models.csv.gz');self.fields=read_json(self.root/'02_data/fields.json')
        self.ranks=self.read('rank_stability.csv.gz').query("objective=='auc'")
        self.jac=self.read('jaccard.csv').query("algorithm=='RF' and objective=='auc'").set_index(['strategy','domain'])
        self.dom=self.read('domain_summary.csv').query("objective=='auc'").set_index(['strategy','domain'])
        self.impact=self.read('participant_influence.csv.gz').query("algorithm=='RF' and objective=='auc'").groupby('strategy').delta_after_omission.agg(['min','max'])
        self.stage=self.read('selection_stage_counts.csv.gz').query("partition=='outer' and C==1").groupby('domain').median(numeric_only=True)
        self.meta=read_json(self.root/'run.json');self.out=self.root/'08_delivery';self.out.mkdir(exist_ok=True)
        self.search=read_json(self.root/'01_protocol/search.json')
        self.n=self.fields['cohort'];self.pos=self.fields['positive'];self.neg=self.fields['negative']
    def rf(self,s):return self.master.loc['RF',s,'auc']
    def comp(self,s,r):return self.cc.loc[s,r]
    def pair_rows(self,family):
        paired=self.comparisons[self.comparisons.family==family]
        return [[(('XGBoost' if r.algorithm=='XGB' else r.algorithm)+' ' if family=='HbA1c clinical reference' else '')+strategy_label(r.model),
                strategy_label(r.reference),delta(r),prob(r.raw_p),prob(r.holm_p)] for r in paired.itertuples()]
def chinese(t):
    d=document('大腿 MRI 预测糖代谢异常的返修结果',f'{t.meta["batch"]}　{t.search["version"]}　seed{t.search["outer"][2]}')
    m=t.rf;a=t.comp(QC,C);b=t.comp(FULL,QC);h=t.comp(HBP,HBC);p=m(COMPACT);fd=m(PAIR_C)
    tx(d,f'本批 {t.n} 人中，{t.pos} 人有 OGTT 定义的糖代谢异常，{t.neg} 人糖耐量正常。三种算法共用外层五折十次重复（种子 {t.search["outer"][2]}）、内层五折两次重复（种子 {t.search["inner"][2]}）。下表可直接作为正文 Table 2 的预测模型部分。')
    tb(d,['随机森林输入','按人平均 OOF AUC（95% CI）','十次完整 AUC 均值 ± SD','准确率','敏感度','特异度','Brier'],
       [[strategy_label(s),ci(m(s)),reps(m(s)),f(m(s).accuracy),f(m(s).sensitivity),f(m(s).specificity),f(m(s).brier)] for s in CORE],[2.14,2.22,2.03,1.,1.,1.,.84])
    ranking_link(cap(d,'先平均每人十次留出概率再计算主 AUC。另一列先在每次完整重复计算 AUC，再汇总十个值。分类阈值为 0.50。'),'查看全部模型效果排行')
    heading(d,'本批对文章主张的判断')
    core_sig=int(t.comparisons.loc[t.comparisons.family=='Core strategies','holm_significant'].sum())
    tx(d,f'定量 MRI 加临床相对临床的 ΔAUC 为 {delta(a)}，原始 P={prob(a.raw_p)}，Holm P={prob(a.holm_p)}。全部 21 项核心比较中，{core_sig} 项达到家族校正后的 0.05 标准。')
    tx(d,f'在定量 MRI 与临床的基础上加入影像组学，ΔAUC 为 {delta(b)}，Holm P={prob(b.holm_p)}。历史固定双表型的 AUC 为 {fd.auc:.3f}，平均折内训练－测试差距为 {fd.mean_train_test_gap:.3f}；完整融合模型的差距为 {m(FULL).mean_train_test_gap:.3f}。')
    focus=t.read('radiomics_focus.csv').set_index('model');v=focus.loc[RC]
    tx(d,f'两种影像各配年龄、性别及 BMI 时，影像组学相对定量 MRI 的 ΔAUC 为 {v.delta_auc:+.4f}（95% CI {v.ci_low:+.4f} 至 {v.ci_high:+.4f}）。')
    final=t.comparisons[(t.comparisons.family=='Final RF vs clinical')&(t.comparisons.model==COMPACT)].set_index('reference_algorithm')
    x=t.comparisons[(t.comparisons.family=='XGB incremental')&(t.comparisons.model==FULL)&(t.comparisons.reference==QC)].iloc[0]
    tx(d,f'内层自选简约 RF 相对仅临床 RF 的 ΔAUC 为 {final.loc["RF","delta_auc"]:+.4f}（Holm P={prob(final.loc["RF","holm_p"])}），相对仅临床 LR 为 {final.loc["LR","delta_auc"]:+.4f}（Holm P={prob(final.loc["LR","holm_p"])}）。自主 XGBoost 完整融合的 AUC 为 {x.model_auc:.4f}，相对定量＋临床为 {x.delta_auc:+.4f}（Holm P={prob(x.holm_p)}）。')
    pg(d,'影像组学能否改善定量 MRI 加临床的预测')
    tb(d,['模型（参照为 Quantitative+Clinical）','ΔAUC（95% CI）','原始 P','Holm P','ΔBrier（95% CI）','AUC 较高／相同／较低'],[
       [strategy_label(name),delta(z,4),prob(z.raw_p),prob(z.holm_p),f'{z.delta_brier:+.4f} ({z.delta_brier_low:+.4f}, {z.delta_brier_high:+.4f})',f'{int(z.better)} / {int(z.tied)} / {int(z.worse)}'] for name,z in focus.iterrows()],[2.34,2.19,.90,.89,2.32,1.56],10.5,48)
    cap(d,'第一行衡量加入影像组学的增量。第二行衡量两种影像各自加临床的差距。ΔBrier 小于零表示预测概率的均方误差下降。最右栏按十次完整重复计算。')
    z=focus.loc[FULL]
    stat='经核心家族 Holm 校正后达到 0.05 标准' if z.holm_p<.05 else '经核心家族 Holm 校正后未达到 0.05 标准'
    tx(d,f'本批融合相对基准的 AUC 差值为 {z.delta_auc:+.4f}，{stat}。影像组学＋临床与定量 MRI＋临床的差距用上表区间描述。')
    d.add_picture(str(t.root/'FIGURES/RF_radiomics_increment.png'),width=Inches(7.7))
    pg(d,'哪些类别和特征实际进入了模型')
    cap(d,'每份新名单由本训练分区形态、一阶或 GLCM 纹理类内袋外重要性前两项组成。各类名单与零项、域内 LASSO、全域袋外名单共同竞争。表内为按 AUC 选优的 50 个外层随机森林。')
    winning=t.read('radiomics_winning_rules.csv').query("algorithm=='RF' and objective=='auc'")
    def wins(group,cat):
        return int(((winning.strategy==group)&(winning.winning_rule==cat)).sum())
    tb(d,['策略','零项规则','LASSO','全域袋外','形态前二','一阶前二','GLCM 前二'],[[strategy_label(g)]+[wins(g,k) for k in ['zero','lasso','global_oob',*R_FAMILIES]] for g in [R,RC,QR,FULL]],[2.55,1.25,1.17,1.33,1.32,1.28,1.30],10.6,42)
    freq=t.read('feature_frequency.csv.gz').query("algorithm=='RF' and objective=='auc' and domain=='R' and selected_folds>0")
    top=[]
    for g in [FULL,RC]:
        for fam,label in [('shape','形态'),('firstorder','一阶'),('glcm','GLCM')]:
            sub=freq[(freq.strategy==g)&(freq.feature_family==fam)].sort_values(['selected_folds','feature'],ascending=[False,True]).head(2)
            names='；'.join(f'{row.feature}（{row.selected_folds}/50）' for row in sub.itertuples()) or '本类入选 0 项'
            top.append([strategy_label(g),label,names])
    tb(d,['模型','类别','本类入选次数最多的两项特征（外层折数）'],top,[2.1,1.0,7.1],10.1,41)
    cap(d,'名单获选与变量入选分别计数，同类变量也可经 LASSO 或全域袋外名单入选。FEATURE_SELECTION_SUMMARY 保留每个变量含 0/50 的频率、每个分区的三个提名及固定 Q 名单。')
    pg(d,'概率质量与三种算法的直接对照')
    tb(d,['随机森林输入','平衡准确率','log-loss','校准截距','校准斜率','训练 AUC','训练－测试差','平均影像数'],
       [[strategy_label(s),f(m(s).balanced_accuracy),f(m(s).logloss),f(m(s).calibration_intercept),f(m(s).calibration_slope),f(m(s).mean_train_auc),f(m(s).mean_train_test_gap),f'{m(s).mean_Q+m(s).mean_R:.1f}'] for s in CORE],[2.22,1.19,1.05,1.1,1.1,1.13,1.26,1.15])
    heading(d,'七种相同输入策略的受试者级 AUC')
    tb(d,['输入','LR','RF','XGBoost','输入','LR','RF','XGBoost'],
       [[z for s in pair for z in ([strategy_label(s)]+[f(t.master.loc[alg,s,'auc'].auc) for alg in ['LR','RF','XGB']] if s else ['—']*4)] for pair in [(C,QC),(Q,RC),(R,FULL),(QR,None)]],[2.12,.96,.95,1.06,2.12,.96,.95,1.06])
    cap(d,'临床为年龄、性别和 BMI。表中 XGBoost 自主选择候选规则并比较六组参数；LR 使用主 RF 给出的组学规则。各融合组都固定同算法、同分区的定量基准。英文补充表 S6 列出完整指标，另列 RF 引导的 XGBoost 对照。')
    pg(d,'七种核心输入的全部二十一项配对比较')
    cd=t.comparisons[t.comparisons.family=='Core strategies'];rows=[]
    for r in cd.itertuples():rows.append([strategy_label(r.model),strategy_label(r.reference),f'{r.delta_auc:+.3f}',f'{r.ci_low:+.3f} 至 {r.ci_high:+.3f}',prob(r.raw_p),prob(r.holm_p)])
    tb(d,['模型','参照','ΔAUC','逐项 95% CI','DeLong P','Holm P'],rows,[2.48,2.48,.95,1.94,1.17,1.18],9.9,26)
    cap(d,'ΔAUC 为模型减去参照。5,000 次按结局分层的受试者配对重抽样提供区间。双侧 P 来自配对 DeLong 检验。')
    pg(d,'七种输入的 AUC 差值与简约模型曲线')
    mat=t.read('matrix_delta_auc.csv').set_index('row_minus_column')
    tb(d,['行减列',*[strategy_label(s).replace('+','+\n') for s in CORE]],[[strategy_label(s),*[f'{mat.loc[s,k]:+.3f}' if s!=k else '—' for k in CORE]] for s in CORE],[2.33]+[1.12]*7,10,38)
    cap(d,'同一受试者的配对差值。正值表示该行模型 AUC 较高；上一页给出每个差值的区间及检验。')
    d.add_picture(str(t.root/'FIGURES/RF_parsimonious_and_overall.png'),width=Inches(9.10))
    cap(d,'临床基线、历史固定双表型、嵌套双表型，以及由内层验证选出的简约和整体 RF。每人贡献一个平均留出概率。')
    pg(d,'简约表型的判别稳定性与测量负担')
    tx(d,'固定单项分别使用 IMAT/肌肉或肌肉脂肪分数第 25 百分位（P25）。历史固定双项同时使用两者；固定三项增加皮下脂肪/总软组织。嵌套方案在训练折中从七项生理指标选择指定数量的表型。')
    tb(d,['策略','按人 AUC（95% CI）','十次 AUC 均值 ± SD','Brier','校准斜率','训练－测试差','影像项数'],
       [[strategy_label(s),ci(m(s)),reps(m(s)),f(m(s).brier),f(m(s).calibration_slope),f(m(s).mean_train_test_gap),f'{m(s).mean_Q+m(s).mean_R:.2f}'] for s in [PAIR_I,IMAT,SMFF,PAIR_C,TRIPLE,N1,N2,N3,COMPACT,OVERALL]],[2.67,2.07,1.75,.82,.98,1.06,.91],10,48)
    pp=t.read('panel_frequency.csv').query("algorithm=='RF' and objective=='auc' and strategy==@N2").sort_values('selected_folds',ascending=False).iloc[0]
    feat='＋'.join(TRA.get(x,x) for x in pp.features.split(';'))
    cap(d,f'Clinical 表示年龄、性别和 BMI。嵌套双表型最常选中 {feat}，共 {pp.selected_folds}/50 折。IMAT/肌肉与 IMAT/总软组织采用不同分母。')
    tx(d,f'正文可用历史固定双表型展示明确的测量组合，以训练内自选简约流程作为补充。后者 AUC {ci(p)}，平均使用 {p.mean_Q:.2f} 项影像指标。整体自选 RF AUC 为 {ci(m(OVERALL))}。这两种自选流程均由各外层训练集独立决定。')
    pg(d,'简约模型的配对检验与筛选路线的证据')
    tb(d,['简约模型','参照','ΔAUC（95% CI）','原始 P','Holm P'],t.pair_rows('Parsimonious phenotypes'),[2.60,2.65,2.65,1.15,1.15],9.9,37)
    heading(d,'定量 MRI 基准中的两项筛选比较')
    tb(d,['路线','参照','ΔAUC（95% CI）','原始 P','Holm P'],t.pair_rows('Selection routes'),[2.60,2.65,2.65,1.15,1.15],9.7,33)
    cap(d,'两项定量筛选比较构成独立 Holm 家族。含影像组学的策略使用本方案的三类提名候选。')
    pg(d,'临床参照与阈值决策')
    tb(d,['含 HbA1c 的 RF','按人 AUC（95% CI）','十次 AUC 均值 ± SD','Brier','校准斜率','训练－测试差'],
        [[strategy_label(s),ci(m(s)),reps(m(s)),f(m(s).brier),f(m(s).calibration_slope),f(m(s).mean_train_test_gap)] for s in [HBC,HBQ,HBF,HBP]],[2.84,2.13,1.87,1.,1.15,1.23])
    tb(d,['模型','参照','ΔAUC（95% CI）','原始 P','Holm P'],t.pair_rows('HbA1c clinical reference'),[2.85,2.45,2.60,1.15,1.16],10.2,47)
    tx(d,f'在已有临床变量及 HbA1c 时加入固定双表型，ΔAUC 为 {delta(h)}，家族校正 P={prob(h.holm_p)}。空腹和 120 分钟血糖参与结局定义；HbA1c 在此提供一个独立于标签定义的临床参照。')
    heading(d,'相同干预阈值下的净获益')
    dca=t.read('dca.csv').query("algorithm=='RF' and objective=='auc'").set_index(['strategy','threshold'])
    tb(d,['阈值','全部干预','均不干预',*[strategy_label(s) for s in [C,QC,FULL]],'Inner-selected parsimonious+Clinical'],
       [[f'{v:.0%}',f(dca.loc[C,v].treat_all),'0.000',*[f(dca.loc[s,v].net_benefit) for s in [C,QC,FULL,COMPACT]]] for v in [.20,.35,.50]],[.66,.9,.90,.90,1.72,2.46,2.61],10)
    cap(d,'三个示例阈值便于读数；对应的完整决策曲线覆盖 0.05–0.80。实际采用哪一干预阈值，仍取决于漏诊与额外检查的代价。')
    pg(d,'重复验证与特征筛选稳定性')
    tb(d,['RF 策略','十次 AUC 中位数（IQR）','最小–最大','平均 Q / R 数','影像 Jaccard','训练－测试差'],
       [[strategy_label(s),f'{m(s).repeat_auc_median:.3f} ({m(s).repeat_auc_q1:.3f}–{m(s).repeat_auc_q3:.3f})',f'{m(s).repeat_auc_min:.3f}–{m(s).repeat_auc_max:.3f}',f'{m(s).mean_Q:.1f} / {m(s).mean_R:.1f}',f(t.jac.loc[s,'imaging']['mean']),f(m(s).mean_train_test_gap)] for s in [*CORE,PAIR_C,COMPACT]],[2.17,2.14,1.53,1.48,1.43,1.46],10.2,48)
    st=t.stage;g=t.impact.loc[COMPACT];rr=t.dom.loc[FULL,'R']
    tx(d,f'候选定量特征 {len(t.fields["Q"])} 项、影像组学 {len(t.fields["raw_R"])} 项，技术筛选后保留组学 {len(t.fields["R"])} 项。完整外层训练折内，域内相关性筛选后的中位数为定量 {st.loc["Q","after_rho"]:.0f} 项、组学 {st.loc["R","after_rho"]:.0f} 项。完整融合中，组学占绝对 SHAP 贡献的 {rr.abs_shap_share:.1%}；其独立预测增量见配对比较。')
    tx(d,f'固定折外预测后逐次移除一人，自选简约模型 AUC 的变化为 {g["min"]:+.3f} 至 {g["max"]:+.3f}。Jaccard 只平均至少一边含影像特征的配对，临床基线因此留空。')
    pg(d,'留出受试者的解释及概率选优敏感性')
    rank=t.ranks[t.ranks.strategy==COMPACT].nlargest(7,'abs_shap_all_folds')
    tb(d,['自选简约 RF 的输入','入选 / 50','SHAP 前三 / 50','入选时名次中位数','50 折平均 |SHAP|','置换 AUC 下降'],
       [[TRA.get(r.feature,r.feature),r.selected_folds,r.shap_top3_folds,f'{r.shap_rank_median:.1f}',f(r.abs_shap_all_folds),f(r.permutation_mean_all_folds)] for r in rank.itertuples()],[2.70,1.23,1.49,1.62,1.62,1.55],10.2,48)
    cap(d,'各折在留出受试者中以平均绝对 TreeSHAP 排名。全折平均将未入选的折记为零；置换重要性是打乱该特征造成的留出 AUC 平均下降。该表说明模型如何使用表型，因果机制和独立关联需通过各自的研究设计评价。')
    heading(d,'内层选优指标如何影响输出概率')
    strategies=[C,Q,R,QR,QC,RC,FULL,PAIR_C]
    tb(d,['输入','AUC 选优／log-loss 选优：AUC','两种选优的 Brier','两种选优的校准斜率'],
       [[strategy_label(s),f(m(s).auc)+' / '+f(t.master.loc['RF',s,'logloss'].auc),f(m(s).brier)+' / '+f(t.master.loc['RF',s,'logloss'].brier),
         f(m(s).calibration_slope)+' / '+f(t.master.loc['RF',s,'logloss'].calibration_slope)] for s in strategies],[2.35,3.37,2.25,2.24],10,40)
    pg(d,'影像模型的 ROC 校准与决策曲线')
    d.add_picture(str(t.root/'FIGURES/RF_clinical_fusion.png'),width=Inches(9.9))
    cap(d,'临床基线及三种影像加临床模型。ROC 与决策曲线使用每人平均 OOF 概率；校准图以最多五个等频组呈现实际发生比例。')
    heading(d,'返修时如何表述')
    tx(d,'正文可以据实说明影像的判别信息、影像组学增加的模型复杂度，以及重复验证中的样本内稳定性。当前证据支持保留简约表型作为后续验证候选。样本量、外部人群和不同扫描条件仍限制推广范围。')
    pg(d,'本轮结果能回应哪些审稿意见')
    influence=t.impact.loc[COMPACT]
    if read_json(t.root/'07_influence_refit/status.json')['applicable']:
        sr=t.read('refit_summary.csv').set_index('strategy')
        tx(d,f'针对个体影响，删除原稿指定受试者后，完整融合 RF 在相同其余受试者上的 AUC 改变 {sr.loc[FULL,"delta_auc"]:+.4f}，自选简约 RF 改变 {sr.loc[COMPACT,"delta_auc"]:+.4f}。后文列出全部三个重拟合模型和入选频率变化。')
    tb(d,['审稿人的问题','本批证据与可写入回复的判断'],[
       ['编辑与审稿人 1：模型差异显著吗？',f'七种 RF 输入均在同一批人上配对。21 项比较中 {core_sig} 项通过 Holm 校正。Quantitative+Clinical 相对 Clinical 的差值为 {delta(a)}。正文并列报告效应量、区间与校正 P。'],
       ['审稿人 1：高维模型是否过拟合？',f'给出全部 50 折训练、测试 AUC 和筛选频率。Quantitative+Radiomics+Clinical 的平均训练－测试差为 {m(FULL).mean_train_test_gap:.3f}，Fixed two phenotypes+Clinical 为 {fd.mean_train_test_gap:.3f}。这些数字直接反映模型复杂度的代价。'],
       ['审稿人 1：影像组学和 HbA1c 各能增加什么？',f'在 Quantitative+Clinical 基础上加入 Radiomics 的 ΔAUC 为 {delta(b)}。在 Clinical+HbA1c 基础上，加入固定双表型为 {delta(h)}，Holm P={prob(h.holm_p)}。表中同时给出两项差值及其区间。'],
       ['审稿人 3：少数个体是否主导结果？SHAP 排名稳定吗？',f'在固定折外预测上逐人移除，自选简约 RF 的 AUC 变化为 {influence["min"]:+.3f} 至 {influence["max"]:+.3f}。各表型在 50 折进入前三的次数见前表。可由此解释模型使用了哪些测量，生理机制另需证据。'],
       ['编辑与两位审稿人：样本量、病例构成和外部泛化',f'本批有 {t.n} 人，分析目标是同期 OGTT 定义的复合结局。报告病例构成、置信区间和重复间波动可以交代精度。独立中心、不同扫描仪上的表现以及各糖代谢亚组的预测能力，仍需相应队列。'],
       ['扫描稳定性、分割误差与实际应用', '本批量化受试者变化时的筛选稳定性。扫描参数与分割边界扰动的影响需用重复采集或不同分割测量。原稿约 9 秒对应 Dixon 序列采集，工作流耗时和筛查成本需另行测量。']
    ],[3.12,7.08],10.5,78)
    from report_additions import add_sections
    add_sections(d,t)
    pg(d,'结果查阅及投稿位置')
    tb(d,['投稿内容','本轮交付与工作表'],[
       ['正文 Table 2 与摘要','MASTER_MODEL_PERFORMANCE.xlsx → RF seven。将十次完整重复的均值与按人平均的 AUC 分列。'],
       ['全部模型效果排行','本报告末尾为完整排行。主工作簿 Overall ranking 对应同一张表，可按算法、输入策略和选优指标筛选。'],
       ['补充 Table S6','同一主表 → LR seven、XGB seven、All models；英文 Word 给出可编辑的七策略对照表。'],
       ['重复性与过拟合','REPEATED_CV_PERFORMANCE.xlsx → Ten repetitions、Distributions；OUTER_FOLD_PERFORMANCE.xlsx → Outer folds、Fold gap distribution。'],
       ['模型差异及多重性','PAIRWISE_STATISTICAL_COMPARISONS.xlsx → Two clinical questions 查看两项重点，Paired by repetition 查看逐次差值，Core 21 及 7x7 delta AUC 查看全部核心比较。'],
       ['2.3 的基线与算法对照','同一配对工作簿 → Final RF vs clinical、XGB vs RF、XGB incremental、HbA1c comparisons。自主和引导路线分别见主工作簿 XGB seven、XGB guided comparator。'],
       ['个体重拟合及三类提名消融','主工作簿 → Cook refit performance、Nomination ablation。筛选工作簿 → Cook refit frequencies、Sphericity and wins、Sphericity outer folds。'],
       ['补充 Methods S2 与筛选结果','FEATURE_SELECTION_SUMMARY.xlsx → Three family nominations 查看三类候选，Winning R rules 查看逐折入选，Fixed Q by partition 核对定量基准，Frequency including zero 查看全部特征。'],
       ['受试者预测与个别病例影响','OOF_PREDICTIONS.xlsx → Participant averages、Each held-out prediction、Leave-one-person influence。'],
       ['Methods S3 与 Table S10','MODEL_CONFIGURATIONS.xlsx → Outer configurations、Route frequencies、Inner RF decisions、RF 23 configurations。'],
       ['图 4、图 5 与补充解释','MODEL_INTERPRETABILITY.xlsx → SHAP rank stability、Rank agreement、Ten permutations、Raw held-out SHAP。FIGURES 内每图均有 PNG、PDF 和 SVG。'],
       ['逐点回复','英文返修材料按编辑、审稿人 1 与审稿人 3 的实际编号定位，包含可编辑措辞及证据出处。']
    ],[2.52,7.70],10.8,66)
    add_ranking(d,t)
    clean_title(d);d.save(t.out/'JIIM大修_预测模型结果汇总.docx')
if __name__=='__main__':chinese(Tables(sys.argv[1]))
