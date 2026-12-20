"""Selection stability, held-out rankings and single-patient SHAP reconstruction."""
from revision_design import *
from fold_outputs import fold_records,fold_inputs
from collections import Counter
from itertools import combinations
from scipy.stats import rankdata

def selection(root,models,fields,out):
    dictionary=pd.read_csv(root/'02_data/feature_dictionary.csv').set_index('feature')
    frequency=[];similarity=[];all_pairs=[];panel=[];counts=[]
    for (alg,s,obj),g in models.groupby(['algorithm','strategy','objective']):
        tag=dict(algorithm=alg,strategy=s,objective=obj);sets=[set(json.loads(v)) for v in g.features];nf=len(sets)
        freq=Counter(f for fs in sets for f in fs)
        for f,row in dictionary.iterrows():
            frequency.append(dict(**tag,feature=f,domain=row.domain,feature_family=row.family,technically_eligible=row.eligible,selected_folds=freq[f],folds=nf,frequency=freq[f]/nf))
        for domain,universe in [('Q',fields['Q']),('R',fields['R']),('imaging',fields['Q']+fields['R'])]:
            subsets=[fs.intersection(universe) for fs in sets];js=[];empties=0
            for a,b in combinations(range(nf),2):
                union=subsets[a]|subsets[b]
                if union:v=len(subsets[a]&subsets[b])/len(union);js.append(v)
                else:v=np.nan;empties+=1
                all_pairs.append(dict(**tag,domain=domain,outer_a=a+1,outer_b=b+1,jaccard=v))
            similarity.append(dict(**tag,domain=domain,nonempty_pairs=len(js),both_empty_pairs=empties,empty_folds=sum(not a for a in subsets),
                                   mean=np.mean(js) if js else np.nan,median=np.median(js) if js else np.nan))
        for field in ['nQ','nR','n_total']:
            a=g[field];counts.append(dict(**tag,field=field,mean=a.mean(),sd=a.std(),median=a.median(),q1=a.quantile(.25),q3=a.quantile(.75),minimum=a.min(),maximum=a.max()))
        if s in [N1,N2,N3,HBN,COMPACT,IMAT,SMFF,PAIR_C,TRIPLE]:
            observed=Counter(frozenset(fs.intersection(POOL)) for fs in sets)
            sizes={N1:[1],N2:[2],N3:[3],HBN:[2],COMPACT:[1,2,3],IMAT:[1],SMFF:[1],PAIR_C:[2],TRIPLE:[3]}[s]
            for k in sizes:
                for fs in panels()[k]:panel.append(dict(**tag,size=k,features=';'.join(fs),selected_folds=observed[frozenset(fs)],frequency=observed[frozenset(fs)]/nf))
    for data,name in [(frequency,'feature_frequency.csv.gz'),(similarity,'jaccard.csv'),(all_pairs,'jaccard_pairs.csv.gz'),(panel,'panel_frequency.csv'),(counts,'feature_counts.csv')]:csv(data,out/name)
def explanation(root,models,fields,out):
    rf=models[models.algorithm=='RF'];results=[];domains=[];philist=[];bases=[];ranking=[];ten_perm=[]
    for i in range(50):
        tag=dict(repetition=i//5+1,fold=i%5+1);fold=foldname(i)
        pick=rf[(rf.repetition==tag['repetition'])&(rf.fold==tag['fold'])]
        folder=root/'05_explanation'/fold
        phi=pd.read_csv(folder/'participant_shap.csv.gz',dtype={'patient_id':str},float_precision='round_trip')
        im=pd.DataFrame(read_json(folder/'importance.json'));im['domain']=np.select([im.feature.isin(fields['Q']),im.feature.isin(fields['R'])],['Q','R'],default='Clinical')
        mp=pick[['strategy','objective','model_id']]
        sums=phi[['model_id','patient_id','expected_probability','predicted_probability']].drop_duplicates().merge(mp,on='model_id').assign(**tag)
        bases.append(sums.drop(columns='model_id'))
        v=phi[phi.feature!='__baseline__'][['model_id','patient_id','feature','raw_value','shap']].merge(mp,on='model_id')
        philist.append(v.drop(columns='model_id').assign(**tag))
        v=im.merge(mp,on='model_id').drop(columns='model_id').assign(**tag)
        for col,new in [('mean_abs_shap','shap_rank'),('mean_auc_drop','permutation_rank')]:
            v[new]=v.groupby(['strategy','objective'])[col].rank(ascending=False,method='min')
        for r in v.itertuples():
            ten_perm.append(dict(strategy=r.strategy,objective=r.objective,**tag,feature=r.feature,**{f'drop_{j+1}':x for j,x in enumerate(r.all_10)}))
        results.append(v.drop(columns='all_10'))
        for z in mp.itertuples():
            g=v[(v.strategy==z.strategy)&(v.objective==z.objective)];total=g.mean_abs_shap.sum()
            for dm in ['Q','R','Clinical']:
                a=g[g.domain==dm];domains.append(dict(strategy=z.strategy,objective=z.objective,**tag,domain=dm,count=len(a),
                  input_share=len(a)/len(g) if len(g) else 0,abs_shap_share=a.mean_abs_shap.sum()/total if total else np.nan))
    detail=pd.concat(results,ignore_index=True);csv(detail,out/'heldout_importance.csv.gz');csv(ten_perm,out/'permutation_ten_per_fold.csv.gz')
    ds=pd.DataFrame(domains);csv(ds,out/'domain_by_fold.csv.gz')
    csv(ds.groupby(['strategy','objective','domain'],as_index=False)[['count','input_share','abs_shap_share']].mean(),out/'domain_summary.csv')
    for keys,g in detail.groupby(['strategy','objective','domain','feature']):
        r=g.shap_rank;d=g.mean_auc_drop;n=len(g)
        ranking.append(dict(zip(['strategy','objective','domain','feature'],keys),selected_folds=n,shap_rank_mean_when_selected=r.mean(),shap_rank_median=r.median(),
             shap_rank_q1=r.quantile(.25),shap_rank_q3=r.quantile(.75),shap_top3_folds=(r<=3).sum(),shap_top5_folds=(r<=5).sum(),
             shap_top3_rate_all=(r<=3).sum()/50,shap_top5_rate_all=(r<=5).sum()/50,
             abs_shap_when_selected=g.mean_abs_shap.mean(),abs_shap_all_folds=g.mean_abs_shap.sum()/50,permutation_drop_when_selected=d.mean(),permutation_sd=d.std(),
             positive_drop_fraction=(d>0).mean(),permutation_mean_all_folds=d.sum()/50))
    summary=pd.DataFrame(ranking);csv(summary,out/'rank_stability.csv.gz')
    comparisons=[]
    for (s,obj),g in detail.groupby(['strategy','objective']):
        ranked={key:set(sub.loc[sub.shap_rank<=3,'feature']) for key,sub in g.groupby(['repetition','fold'])}
        sets=[ranked.get((i//5+1,i%5+1),set()) for i in range(50)]
        js=[len(a&b)/len(a|b) for a,b in combinations(sets,2) if a|b]
        comparisons.append(dict(strategy=s,objective=obj,k=3,pairs=len(js),mean_top3_jaccard=np.mean(js) if js else np.nan,median_top3_jaccard=np.median(js) if js else np.nan))
    csv(comparisons,out/'shap_top3_agreement.csv')
    ph=pd.concat(philist,ignore_index=True);csv(ph,out/'heldout_SHAP_all.csv.gz')
    keys=['strategy','objective','patient_id'];agg=ph.groupby(keys+['feature']).shap.agg(['size','sum']).reset_index()
    agg['mean_shap']=agg['sum']/10;csv(agg.drop(columns='sum').rename(columns={'size':'repeats_selected'}),out/'patient_SHAP_mean.csv.gz')
    bs=pd.concat(bases,ignore_index=True);base=bs.groupby(keys).agg(base=('expected_probability','mean'),predicted=('predicted_probability','mean'),reps=('predicted_probability','size')).reset_index()
    check=base.merge(agg.groupby(keys).mean_shap.sum().rename('sum_shap').reset_index(),on=keys,how='left').fillna({'sum_shap':0})
    probs=pd.read_csv(out/'oof_mean.csv.gz',dtype={'patient_id':str}).query("algorithm=='RF'")
    check=check.merge(probs[keys+['p']],on=keys,validate='one_to_one')
    check['residual']=check.base+check.sum_shap-check.p
    assert len(check)==len(probs) and (check.reps==10).all() and check.residual.abs().max()<1e-5 and (check.predicted-check.p).abs().max()<1e-12
    csv(check,out/'SHAP_additivity.csv.gz')
def nomination_tables(root,models,fields,out):
    """Preserve the proposed pairs and the actual incremental input in every fitting split."""
    membership=[];q_records=[];final_rules=[];grids=[]
    q_universe=set(fields['Q']);r_universe=set(fields['R'])
    for i in range(50):
        fold=foldname(i);folder=root/'04_models'/fold;tag=dict(repetition=i//5+1,fold=i%5+1)
        anchors=[None]+[read_json(root/'03_quantitative_baselines'/fold/f'inner{j:02d}.json.gz')['models'] for j in range(1,11)]
        for block in read_json(folder/'radiomics_nominations.json.gz'):
            nominees={r['rule'][0]:r['features'] for r in block['rules'] if r['rule'][-1]=='top2'}
            for family_name in R_FAMILIES:
                names=nominees.get(family_name,[])
                membership.append(dict(**tag,partition=block['partition'],pilot='with clinical' if block['clinical'] else 'image only',
                       family=family_name,available=len(names)==2,feature_names=' | '.join(names)))
        for alg in GRID:
            base=folder/alg
            exact={(r['strategy'],r['objective']):r for r in fold_records(base)}
            inner={(r['strategy'],r['objective']):r['features'] for r in fold_inputs(base)}
            for (group,obj),row in exact.items():
                core=group.split(' | ')[0]
                if core not in R_GROUPS:continue
                selected=[f for f in row['features'] if f in r_universe]
                final_rules.append(dict(**tag,algorithm=alg,strategy=group,objective=obj,winning_rule=row['chosen_route'],
                    rule=json.dumps(row['rule'][3:]),n_R=len(selected),radiomics=' | '.join(selected),
                    **{fam:sum(family(f)==fam for f in selected) for fam in R_FAMILIES}))
                if core not in Q_BASE:continue
                baseline=Q_BASE[core]
                local=inner[group,obj]
                for j,features in enumerate([row['features'],*local]):
                    partition='outer' if j==0 else f'inner{j:02d}'
                    if j==0:reference=exact[baseline,obj]['features']
                    else:reference=anchors[j][alg][obj][baseline]['features']
                    expected=[f for f in reference if f in q_universe];actual=[f for f in features if f in q_universe]
                    if expected!=actual:raise ValueError(f'{fold} {partition} {alg} {group} 定量基准不一致')
                    q_records.append(dict(**tag,partition=partition,algorithm=alg,objective=obj,model=group,reference=baseline,
                         quantitative=' | '.join(expected),fusion_quantitative=' | '.join(actual),n_Q=len(actual)))
        grid=pd.read_csv(folder/'RF/inner_candidate_scores.csv.gz')
        grids.append(grid.assign(**tag))
    csv(membership,out/'three_family_nominations.csv')
    csv(final_rules,out/'radiomics_winning_rules.csv');csv(q_records,out/'fixed_quantitative_by_partition.csv.gz')
    full=pd.concat(grids,ignore_index=True)
    summary=full.groupby(['stage','spec','classifier_index'],as_index=False).agg(outer_folds=('fold','size'),
         mean_inner_auc=('mean_inner_AUC','mean'),mean_inner_logloss=('mean_inner_logloss','mean'),mean_inputs=('mean_inputs','mean'))
    csv(summary,out/'RF_grid_summary.csv')

def run(root):
    root=Path(root);out=root/'06_statistics';frame,fields=root_data(root);models=pd.read_csv(out/'outer_models.csv.gz')
    selection(root,models,fields,out);nomination_tables(root,models,fields,out);explanation(root,models,fields,out)
    print('完成全候选入选频率、Jaccard 和全部 RF 的折外解释。',flush=True)
if __name__=='__main__':run(sys.argv[1])
