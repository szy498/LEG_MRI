from revision_design import *
from figures import plt,colors,ScalarMappable,short,export
from scipy.stats import rankdata
from textwrap import fill
LABEL={C:'Clinical',Q:'Quantitative',R:'Radiomics',QR:'Quantitative + radiomics',QC:'Quantitative + clinical',RC:'Radiomics + clinical',FULL:'Full MRI + clinical',
       IMAT:'IMAT/muscle + clinical',SMFF:'SMFF P25 + clinical',PAIR_C:'Fixed pair + clinical',PAIR_I:'Fixed pair alone',TRIPLE:'Fixed triple + clinical',
       N1:'Nested single + clinical',N2:'Nested pair + clinical',N3:'Nested triple + clinical',COMPACT:'Inner-selected parsimonious RF',OVERALL:'Inner-selected overall RF',
       HBC:'Clinical + HbA1c',HBQ:'Quantitative + clinical + HbA1c',HBF:'Full MRI + clinical + HbA1c',HBP:'Fixed pair + clinical + HbA1c'}
SHORT=['C','Q','R','Q + R','Q + C','R + C','Q + R + C']
LABEL[HBN]='Nested pair + clinical + HbA1c'
for group in R_GROUPS:LABEL[guided(group)]=LABEL[group]
SLUG={s:k for s,k in zip(CORE+ [PAIR_C,COMPACT,OVERALL],['Clinical','Quantitative','Radiomics','QR','QC','RC','Full','Fixed_double','Parsimonious','Overall'])}
COL=['#315166','#045796','#22897F','#97733A','#87618C','#4E7D56','#A04C5B'];LS=['--','-','-.',':',(0,(5,2,1,2)),(0,(2,2)),'-'];MK=['s','o','D','^','v','P','X']
def curves(out,alg,items,data,performance,key):
    fig,ax=plt.subplots(1,3,figsize=(15.8,5.85));fig.subplots_adjust(left=.062,right=.985,top=.89,bottom=.26,wspace=.42)
    hs=[];labs=[]
    for j,s in enumerate(items):
        k=alg,s;roc,cal,dca=[v.get_group(k) for v in data];style=dict(c=COL[j],ls=LS[j],lw=2.25)
        h,=ax[0].step(roc.fpr,roc.tpr,where='post',**style)
        ax[1].plot(cal.predicted,cal.observed,marker=MK[j],ms=5,**style);ax[2].plot(dca.threshold,dca.net_benefit,**style)
        hs.append(h);labs.append(LABEL[s]+f' ({performance.loc[k,"auc"]:.3f})')
    for a in ax[:2]:a.plot([0,1],[0,1],':',color='.60',lw=1,zorder=0);a.set(xlim=(0,1),ylim=(0,1.015))
    h,=ax[2].plot(dca.threshold,dca.treat_all,'--',lw=1.1,c='.42');hs.append(h);labs.append('Treat all')
    h=ax[2].axhline(0,ls=':',c='.4',lw=1);hs.append(h);labs.append('Treat none')
    p=performance.loc[(alg,items[0]),'events']/performance.loc[(alg,items[0]),'n']
    ax[2].set(xlim=(.05,.80),ylim=(-.13,min(.99,p+.08)))
    heading=('RF-guided XGBoost' if any(s.endswith(GUIDED) for s in items) else 'Independent XGBoost') if alg=='XGB' else alg
    for a,t,x,y in zip(ax,['Discrimination','Calibration','Decision curves'],['False positive rate','Mean predicted probability','Threshold probability'],['True positive rate','Observed dysglycemia proportion','Net benefit']):
        a.set(title=heading+' · '+t,xlabel=x,ylabel=y);a.set_box_aspect(.86)
    fig.legend(hs,labs,loc='lower center',ncol=3,frameon=False,fontsize=11.6)
    export(fig,out,key)
def forest(out,df,key):
    fig,ax=plt.subplots(figsize=(10,max(4.6,.32*len(df)+1.6)))
    labels=[]
    for j,r in enumerate(df.itertuples()):
        ax.plot([r.ci_low,r.ci_high],[j,j],c='#416F7B',lw=1.7);ax.scatter(r.delta_auc,j,c='#045796' if r.holm_significant else '#58A89E',s=31)
        labels.append(SHORT[CORE.index(r.model)]+' vs '+SHORT[CORE.index(r.reference)])
    ax.axvline(0,ls='--',c='.55',lw=1);ax.set_yticks(range(len(df)),labels);ax.invert_yaxis()
    ax.set(xlabel='Difference in AUC (paired 95% bootstrap interval)',title='RF core strategy comparisons')
    fig.text(.51,.013,'C = clinical, Q = quantitative MRI, R = radiomics',ha='center',fontsize=11);fig.tight_layout(rect=[0,.05,1,1]);export(fig,out,key)
def figures(root):
    root=Path(root);p=root/'06_statistics';out=root/'FIGURES';out.mkdir(exist_ok=True)
    perf=pd.read_csv(p/'master.csv').query("objective=='auc'").set_index(['algorithm','strategy'])
    data=[pd.read_csv(p/(f+'.csv')).query("objective=='auc'").groupby(['algorithm','strategy']) for f in ['roc','calibration','dca']]
    for a in ['RF','LR','XGB']:
        curves(out,a,[C,Q,R,QR],data,perf,a+'_imaging_only')
        curves(out,a,[C,QC,RC,FULL],data,perf,a+'_clinical_fusion')
    curves(out,'RF',[C,PAIR_C,N2,COMPACT,OVERALL],data,perf,'RF_parsimonious_and_overall')
    curves(out,'RF',[HBC,HBQ,HBF,HBP,HBN],data,perf,'RF_HbA1c')
    curves(out,'XGB',[HBC,HBF],data,perf,'XGB_HbA1c')
    curves(out,'XGB',[Q,guided(R),guided(QR)],data,perf,'XGB_RF_guided_imaging_only')
    curves(out,'XGB',[C,QC,guided(RC),guided(FULL)],data,perf,'XGB_RF_guided_clinical_fusion')
    direct=pd.read_csv(p/'paired.csv').query("family=='XGB vs RF'").set_index('model').loc[CORE]
    fig,axes=plt.subplots(1,2,figsize=(10.8,5.0),sharey=True)
    fig.subplots_adjust(left=.18,right=.97,top=.85,bottom=.19,wspace=.30)
    for ax,cd,low,high,title in [(axes[0],'delta_auc','ci_low','ci_high','AUC'),(axes[1],'delta_brier','delta_brier_low','delta_brier_high','Brier score')]:
        ax.axvline(0,ls='--',lw=1,c='#647983')
        for j,(_,row) in enumerate(direct.iterrows()):
            ax.hlines(j,row[low],row[high],color='#438C89',lw=2);ax.scatter(row[cd],j,c='#045796',s=40)
        ax.set_xlabel('XGBoost minus RF');ax.set_title(title+' difference (95% CI)');ax.set_box_aspect(.90)
    axes[0].set_yticks(range(7),SHORT);axes[0].invert_yaxis()
    fig.text(.55,.03,'Q = quantitative MRI     R = radiomics     C = age, sex and BMI',ha='center',fontsize=11.5);export(fig,out,'XGB_vs_RF_paired')
    marker=pd.read_csv(p/'hba1c_marker.csv').iloc[0]
    if pd.notna(marker.auc):
        curve=pd.read_csv(p/'hba1c_marker_roc.csv');fig,ax=plt.subplots(figsize=(5.5,5.2))
        ax.step(curve.fpr,curve.tpr,where='post',color='#045796',lw=2.5);ax.plot([0,1],[0,1],':',c='#888888')
        ax.set(xlim=(0,1),ylim=(0,1.015),xlabel='False positive rate',ylabel='True positive rate',title='Measured HbA1c alone')
        ax.text(.97,.055,f'AUC {marker.auc:.3f} (95% CI {marker.auc_low:.3f}–{marker.auc_high:.3f})',transform=ax.transAxes,ha='right',fontsize=11)
        ax.set_box_aspect(.92);fig.tight_layout();export(fig,out,'Measured_HbA1c_ROC')
    comparisons=pd.read_csv(p/'paired.csv').query("family=='Core strategies'");forest(out,comparisons,'RF_all_21_pairwise')
    mat=pd.read_csv(p/'matrix_delta_auc.csv').set_index('row_minus_column').loc[CORE,CORE].values
    fig,ax=plt.subplots(figsize=(7.6,6.4));lim=max(.01,abs(mat).max());cm=colors.LinearSegmentedColormap.from_list('difference',['#976048','#FAFAF7','#177879'])
    im=ax.imshow(mat,cmap=cm,vmin=-lim,vmax=lim)
    for i,j in np.ndindex(mat.shape):ax.text(j,i,'—' if i==j else f'{mat[i,j]:+.3f}',ha='center',va='center',fontsize=12,color='white' if abs(mat[i,j])>.72*lim else '#172F38')
    ax.set_xticks(range(7),SHORT,rotation=35,ha='right');ax.set_yticks(range(7),SHORT);ax.set_title('Paired difference in AUC · row minus column')
    fig.colorbar(im,ax=ax,shrink=.72);fig.tight_layout();export(fig,out,'RF_delta_AUC_matrix')
    rep=pd.read_csv(p/'repetitions.csv').query("algorithm=='RF' and objective=='auc'")
    focus=pd.read_csv(p/'radiomics_focus.csv').set_index('model');delta=pd.read_csv(p/'radiomics_focus_repetitions.csv')
    fig,(left,right)=plt.subplots(1,2,figsize=(10.8,4.8));fig.subplots_adjust(left=.15,right=.97,top=.87,bottom=.27,wspace=.47)
    left.axvline(0,c='#71858C',ls='--',lw=1)
    for j,(s,c) in enumerate([(FULL,'#045796'),(RC,'#26877B')]):
        row=focus.loc[s];left.hlines(j,row.ci_low,row.ci_high,color=c,lw=2);left.scatter(row.delta_auc,j,c=c,s=48)
        v=delta[delta.model==s];right.plot(v.repetition,v.delta_auc,c=c,marker=['o','^'][j],ls=['-','--'][j],label=SHORT[CORE.index(s)])
    left.set_yticks([0,1],['Q + R + C','R + C']);left.set_ylim(1.6,-.6);left.set_title('Paired estimate and 95% CI');left.set_xlabel('AUC difference vs. Q + C')
    right.axhline(0,c='#71858C',ls=':',lw=1);right.set_xticks(range(1,11));right.set_xlabel('Outer repetition');right.set_ylabel('AUC difference vs. Q + C');right.set_title('Ten complete repetitions');right.legend(frameon=False)
    for axis in [left,right]:axis.set_box_aspect(.85)
    fig.text(.54,.048,'Q = quantitative MRI     R = radiomics     C = age, sex and BMI',ha='center',fontsize=12)
    export(fig,out,'RF_radiomics_increment')
    fig,axes=plt.subplots(1,2,figsize=(13,5.7));fig.subplots_adjust(left=.065,right=.98,wspace=.30,top=.94,bottom=.22)
    for ax,col,t in zip(axes,['auc','train_minus_oof'],['AUC across complete repetitions','Training AUC minus OOF AUC']):
        for j,s in enumerate(CORE+[COMPACT]):
            v=rep[rep.strategy==s].sort_values('repetition')[col].to_numpy()
            b=ax.boxplot(v,positions=[j],widths=.55,patch_artist=True,showfliers=False,medianprops={'color':'black'})
            b['boxes'][0].set(facecolor=COL[j%7],alpha=.3);ax.scatter(j+np.linspace(-.12,.12,len(v)),v,s=18,c=COL[j%7])
        ax.set_xticks(range(8),SHORT+['Compact'],rotation=35,ha='right');ax.set_ylabel(t);ax.set_box_aspect(.86)
    export(fig,out,'RF_repetition_and_gap')
    phi=pd.read_csv(p/'patient_SHAP_mean.csv.gz',dtype={'patient_id':str}).query("objective=='auc'")
    imp=pd.read_csv(p/'heldout_importance.csv.gz').query("objective=='auc'");rank=pd.read_csv(p/'rank_stability.csv.gz').query("objective=='auc'")
    frame,_=root_data(root);frame=frame.set_index('Patient_ID');rng=np.random.default_rng(480);cmap=colors.LinearSegmentedColormap.from_list('measured',['#045796','#94BAA7','#AB6538'])
    for s in [*CORE,PAIR_C,COMPACT,OVERALL]:
        ns=rank[rank.strategy==s].nlargest(8,'abs_shap_all_folds').feature.tolist()[::-1]
        a=phi[phi.strategy==s].pivot(index='patient_id',columns='feature',values='mean_shap').reindex(frame.index).fillna(0)
        fs=[f for f in ns if f in a.columns];fig,ax=plt.subplots(1,2,figsize=(13.3,5.3),sharey=True)
        fig.subplots_adjust(left=.27,right=.98,top=.88,bottom=.18,wspace=.23)
        for j,f in enumerate(fs):
            x=frame.loc[a.index,f].to_numpy(float);good=np.isfinite(x);clr=np.full(len(x),.5)
            if good.any():clr[good]=(rankdata(x[good])-.5)/good.sum()
            yp=j+rng.uniform(-.17,.17,len(x));ax[0].scatter(a[f][good],yp[good],c=clr[good],vmin=0,vmax=1,cmap=cmap,s=18,lw=0,alpha=.83)
            if (~good).any():ax[0].scatter(a[f][~good],yp[~good],c='.6',s=16,lw=0)
            g=imp[(imp.strategy==s)&(imp.feature==f)].mean_auc_drop.to_numpy();v=np.r_[g,np.zeros(50-len(g))]
            lo,hi=np.quantile(v,[.25,.75]);ax[1].plot([lo,hi],[j,j],lw=4,c='#73BEB2');ax[1].scatter(v.mean(),j,c='#045796',s=34)
        ax[0].set_yticks(range(len(fs)),[fill(short(f),34) for f in fs],fontsize=12)
        for a0 in ax:a0.axvline(0,c='.6',ls=':',lw=1)
        ax[0].set(xlabel='Mean held-out SHAP (probability)',title='Participant contributions')
        ax[1].set(xlabel='Held-out AUC decrease',title='Permutation mean and fold IQR')
        bar=fig.colorbar(ScalarMappable(norm=colors.Normalize(0,1),cmap=cmap),ax=ax[0],shrink=.67,pad=.02);bar.set_ticks([0,1],labels=['Low','High'])
        fig.suptitle('RF · '+LABEL[s],fontsize=16);export(fig,out,'RF_SHAP_permutation_'+SLUG[s])
    fig,ax=plt.subplots(figsize=(10,5.8));top=rank[rank.strategy==COMPACT].nlargest(8,'shap_top3_folds').iloc[::-1]
    ax.barh(range(len(top)),top.selected_folds,height=.63,color='#B9CED6',label='Selected');ax.barh(range(len(top)),top.shap_top3_folds,height=.34,color='#045796',label='Top 3 by held-out SHAP')
    ax.set_yticks(range(len(top)),[short(f) for f in top.feature]);ax.set(xlim=(0,54),xlabel='Outer folds (out of 50)',title='Stability of the inner-selected parsimonious RF');ax.legend(frameon=False,loc='lower right');fig.tight_layout();export(fig,out,'RF_parsimonious_feature_stability')
if __name__=='__main__':figures(sys.argv[1])
