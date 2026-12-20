from protocol import *
from collections import Counter

def run(root):
    root=Path(root);out=root/'06_statistics';out.mkdir(exist_ok=True)
    frame,meta=root_data(root);sp=read_json(root/'01_protocol/splits.json')
    stage=[];stable=[];outer_group=[];pairs=[];oob=[];coeff=[];manifest=[];inner_freq=[];represent=[];group_imp=[]
    for i,fold in enumerate(sp['folds']):
        fo=foldname(i);base=dict(repetition=i//5+1,fold=i%5+1)
        tags=[('outer',fold['train'],fold['test'])]+[(f'inner{j:02d}',s['train'],s['valid']) for j,s in enumerate(fold['inner'],1)]
        for tag,train,valid in tags:
            path=root/'03_selection'/fo/(tag+'.json.gz');b=read_json(path)
            allowed={sp['participant_ids'][j] for j in train}
            forbidden={sp['participant_ids'][j] for j in set(valid)|set(fold['test'])}
            assert set(b['train_ids'])==allowed and not allowed&forbidden
            manifest.append(dict(**base,partition=tag,training_n=len(train),validation_n=len(valid),source=str(path.relative_to(root)),training_membership_checked=True))
            for dom in ['Q','R']:
                corr=b['correlation'][dom];st=b['stability'][dom]
                for sub in st['ten_subsamples']:assert set(sub['train_ids'])<=allowed
                for f,n in st['counts'].items():
                    inner_freq.append(dict(**base,partition=tag,domain=dom,feature=f,count_out_of_10=n,retained_full=f in corr['retained']))
                for c in CS:
                    counts=Counter(f for s in b['subfolds'] for f in s[dom]['lasso'][str(c)])
                    stage.append(dict(**base,partition=tag,domain=dom,C=c,raw_n=len(meta['raw_R'] if dom=='R' else meta['Q']),
                            eligible_n=len(meta[dom]),constant_n=len(corr['constant']),after_rho=len(corr['retained']),
                            full_lasso=len(b['lasso'][dom][str(c)]),stable4=sum(counts[f]>=4 for f in corr['retained']),
                            stable5=sum(counts[f]==5 for f in corr['retained']),
                            subfold_after_rho=';'.join(str(len(s[dom]['retained'])) for s in b['subfolds']),
                            subfold_L1_nonzero=';'.join(str(len(s[dom]['lasso'][str(c)])) for s in b['subfolds'])))
                if tag!='outer':continue
                for f,rep in corr['removed'].items():represent.append(dict(**base,domain=dom,feature=f,**rep))
                for f1,f2,rho in corr['high_pairs']:pairs.append(dict(**base,domain=dom,a=f1,b=f2,rho=rho))
                for g in st['groups']:
                    reps=[set(s) for s in g['representatives_by_sample']]
                    outer_group.append(dict(**base,domain=dom,members=';'.join(g['members']),
                             representatives=';'.join(g['full_representatives']),same_representatives_count=sum(s==set(g['full_representatives']) for s in reps),
                             representatives_each_sample=json.dumps(g['representatives_by_sample'])))
                for c in CS:
                    pathc=b['lasso'][dom][str(c)]
                    coeff.extend(dict(**base,domain=dom,feature=f,C=c,after_correlation=f in corr['retained'],
                                     beta=pathc.get(f,0.) if f in corr['retained'] else np.nan,
                                     five_subfold_nonzero=sum(f in s[dom]['lasso'][str(c)] for s in b['subfolds']))
                                 for f in meta[dom])
            for s in b['subfolds']:
                train_id=set(s['train_ids']);val_id=set(s['valid_ids'])
                assert train_id|val_id==allowed and not train_id&val_id
            if tag=='outer':
                for f,g,rho in b['cross_domain_high_pairs']:pairs.append(dict(**base,domain='Q–R',a=f,b=g,rho=rho))
                for source,pilot in [('oob','imaging + clinical'),('oob_image','imaging only')]:
                    for dom in ('Q','R'):
                        for rank,v in enumerate(b[source][dom]['scores'],1):
                            oob.append(dict(**base,pilot_inputs=pilot,ranking_pool=dom,rank=rank,feature=v['members'][0],baseline_oob_auc=v['baseline_oob_auc'],drop_auc=v['importance'],three_drops=json.dumps(v['permutation_auc_drop'])))
                for v in b['oob']['correlated_groups']:
                    group_imp.append(dict(**base,members=';'.join(v['members']),n=len(v['members']),baseline_oob_auc=v['baseline_oob_auc'],group_drop_auc=v['importance'],three_drops=json.dumps(v['permutation_auc_drop'])))
    for data,file in [(manifest,'partition_sources_and_membership.csv'),(stage,'selection_stage_counts.csv.gz'),(inner_freq,'subsample_retention_all_partitions.csv.gz'),
                      (outer_group,'outer_representative_stability.csv.gz'),(represent,'outer_correlation_removed.csv.gz'),(pairs,'outer_high_correlations.csv.gz'),
                      (oob,'outer_OOB.csv.gz'),(coeff,'outer_LASSO_coefficients.csv.gz'),(group_imp,'outer_grouped_OOB_permutation.csv.gz')]:
        csv(data,out/file)
    print('已汇总每个训练分区的筛选与成员记录。',flush=True)
if __name__=='__main__':run(sys.argv[1])
