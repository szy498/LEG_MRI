from protocol import *
from revision_design import search_settings, validation_partitions
import platform,importlib.metadata

def read_table(path):
    import openpyxl
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        rows=iter(book['Sheet1'].values);header=next(rows)
        idx=[i for i,n in enumerate(header) if n is not None and str(n).strip()]
        names=[str(header[i]).strip() for i in idx]
        if len(names)!=len(set(names)):raise ValueError(f'{path.name} 有同名列')
        frame=pd.DataFrame([[r[i] for i in idx] for r in rows if any(v is not None for v in r)],columns=names)
    finally:book.close()
    ids=frame.pop('Patient_ID').astype('string').str.strip()
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():raise ValueError(f'{path.name} 的 Patient_ID 需要完整且唯一')
    frame.index=pd.Index(ids,name='Patient_ID')
    return frame.sort_index()

def prepare(root):
    root=Path(root);src=root/'00_input';out=root/'02_data';out.mkdir(exist_ok=True)
    tables={n:read_table(src/n) for n in FILES};cl=tables['clinic.xlsx'].rename(columns={'HbAlc':HBA,'Diabetes_Status':'outcome'})
    ids=cl.index
    y=pd.to_numeric(cl.outcome,errors='raise')
    if y.isna().any() or set(y.unique())!={0,1}:raise ValueError('Diabetes_Status 应为完整的 0/1 结局')
    if not set(cl.Sex.dropna().unique()).issubset({0,1}):raise ValueError('Sex 必须沿用临床表的 0/1 编码')
    if {'FBG=0','FBG=120'}<=set(cl):
        obs=cl[['FBG=0','FBG=120']].apply(pd.to_numeric);valid=obs.notna().all(axis=1)
        agrees=((obs.iloc[:,0]>=6.1)|(obs.iloc[:,1]>=7.8))==y
        if not agrees[valid].all():raise ValueError('Diabetes_Status 与登记的空腹或 120 分钟 OGTT 定义不一致，请核对 '+', '.join(ids[valid&~agrees]))
    matches=[];source={};values={};dup=[]
    for n,frame in tables.items():
        absent=ids.difference(frame.index);extra=frame.index.difference(ids)
        matches.append(dict(table=n,rows=len(frame),included=len(ids),extra_ids=';'.join(extra),missing_ids=';'.join(absent)))
        if len(absent):raise ValueError(f'{n} 缺少受试者 '+', '.join(absent))
        if n=='clinic.xlsx':continue
        for f in sorted(frame):
            v=pd.to_numeric(frame.loc[ids,f],errors='raise')
            if f in values:
                if not np.allclose(v,values[f],equal_nan=True,rtol=0,atol=1e-12):raise ValueError('同名影像列内容不一致 '+f)
                dup.append(dict(feature=f,source=source[f],copy=n))
            else:source[f]=n;values[f]=v
    q=sorted(tables['direc_quan.xlsx'].columns,key=priority)
    if set(POOL)-set(q):raise ValueError('缺少预设定量表型 '+str(sorted(set(POOL)-set(q))))
    allr=sorted(set(values)-set(q),key=priority)
    r=[f for f in allr if not eligible(f,family(f))]
    fields=q+r+CLIN+[HBA];full=pd.concat([pd.DataFrame(values,index=ids),cl[CLIN+[HBA]].apply(pd.to_numeric)],axis=1)
    if np.isinf(full[fields].to_numpy(float)).any():raise ValueError('输入含无穷值，请核对特征单位及导出值')
    if full[fields].isna().all().any():raise ValueError('存在全空候选列 '+str(full[fields].columns[full[fields].isna().all()].tolist()))
    df=full[fields].copy();df.insert(0,'outcome',y.astype(int))
    csv(df.reset_index(),out/'model_data.csv');csv(matches,out/'participant_matching.csv')
    csv(dup,out/'repeated_columns.csv',['feature','source','copy'])
    rows=[]
    for f in q+allr+CLIN+[HBA]:
        col=full[f];fc=family(f) if f in values else 'Clinical'
        reason=eligible(f,fc)
        rows.append(dict(feature=f,domain='Q' if f in q else 'R' if f in allr else 'Clinical',family=fc,
                         source=source.get(f,'clinic.xlsx'),eligible=not bool(reason),reason=reason,
                         missing=col.isna().sum(),unique=col.nunique(),minimum=col.min(),median=col.median(),maximum=col.max()))
    csv(rows,out/'feature_dictionary.csv')
    meta=dict(Q=q,R=r,raw_R=allr,features=fields,cohort=len(ids),positive=int(y.sum()),negative=int((1-y).sum()))
    write_json(out/'fields.json',meta)
    m=full['Muscle_pct_Tissue'];i=full['IMAT_pct_Tissue'];s=full['Subcutaneous_pct_Tissue'];ratio=full[PAIR[0]]
    formulas={'IMAT_pct_Tissue+Subcutaneous_pct_Tissue+Muscle_pct_Tissue=100':(m+i+s)-100,
              'IMAT_to_Muscle_Ratio_pct=100*IMAT_pct_Tissue/Muscle_pct_Tissue':ratio-100*i/m}
    if 'IMAT_Fraction_pct' in q:formulas['IMAT_Fraction_pct=100*IMAT_to_Muscle_Ratio_pct/(100+ratio)']=full['IMAT_Fraction_pct']-100*ratio/(100+ratio)
    csv([dict(definition=k,finite_rows=np.isfinite(v).sum(),max_abs_residual=v.abs().max()) for k,v in formulas.items()],out/'compartment_identities.csv')
    run_info=root/'run.json'
    seeds=read_json(run_info).get('cv_seeds',PLAN_CV_SEEDS) if run_info.is_file() else PLAN_CV_SEEDS
    settings=search_settings(seeds)
    outcomes=y.to_numpy(dtype=int)
    manifest=[]
    for oi,(tr,te) in enumerate(validation_partitions(np.arange(len(df)),outcomes,settings['outer'])):
        sub=[]
        for train,valid in validation_partitions(tr,outcomes,settings['inner']):
            if y.iloc[train].value_counts().min()<5:raise ValueError('当前分区的少数类别不足以支持训练内五折筛选')
            sub.append(dict(train=train,valid=valid))
        manifest.append(dict(name=foldname(oi),train=tr,test=te,inner=sub))
    write_json(root/'01_protocol/splits.json',dict(participant_ids=list(ids),outcomes=y.tolist(),folds=manifest))
    settings['software']={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','xgboost','shap']}
    settings['python']=platform.python_version()
    write_json(root/'01_protocol/search.json',settings)
    print(f"已对齐 {len(ids)} 人，定量 {len(q)}，影像组学 {len(allr)} → {len(r)}，生成 50 个外层划分。划分种子为外层 {seeds['outer']}、内层 {seeds['inner']}。",flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
