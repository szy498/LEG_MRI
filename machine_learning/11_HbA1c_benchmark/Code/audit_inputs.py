from common import *
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import re
from importlib.metadata import version
from protocol import GRID
from forest import measures

def workbook_rows(path,sheet):
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(path) as book:
        strings=[]
        if 'xl/sharedStrings.xml' in book.namelist():
            strings=[''.join(t.text or '' for t in e.iter(ns+'t')) for e in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        result=[];header=None
        with book.open('xl/worksheets/sheet%d.xml'%sheet) as stream:
            for _,row in ET.iterparse(stream,events=['end']):
                if row.tag!=ns+'row':continue
                values={}
                for c in row.findall(ns+'c'):
                    col=re.match('[A-Z]+',c.get('r')).group()
                    value=c.findtext(ns+'v')
                    if c.get('t')=='s':value=strings[int(value)]
                    if c.get('t')=='inlineStr':value=''.join(t.text or '' for t in c.iter(ns+'t'))
                    values[col]=value
                if header is None:header=values
                else:result.append({header[c]:v for c,v in values.items() if c in header})
                row.clear()
    return pd.DataFrame(result).dropna(how='all')

def audit():
    frame=read(RUN/'02_data/model_data.csv').set_index('Patient_ID')
    clinic=workbook_rows(RUN/'00_input/clinic.xlsx',1).set_index('Patient_ID')
    excel=RUN/'08_delivery/OOF_PREDICTIONS.xlsx'
    marker=workbook_rows(excel,5).set_index('Patient_ID')
    av=workbook_rows(excel,2);ya=av[['patient_id','outcome']].drop_duplicates().set_index('patient_id')
    manifest=js(RUN/'01_protocol/splits.json');search=js(RUN/'01_protocol/search.json');info=js(RUN/'run.json')
    y=frame.outcome.astype(int);h=frame.HbA1c
    assert frame.index.is_unique and set(frame.index)==set(clinic.index)==set(marker.index)==set(ya.index)
    clinic=clinic.reindex(frame.index);marker=marker.reindex(frame.index)
    assert not clinic.index.has_duplicates and not marker.index.has_duplicates and not ya.index.has_duplicates
    assert list(frame.index)==manifest['participant_ids'] and np.array_equal(y,manifest['outcomes'])
    assert np.array_equal(y,clinic.Diabetes_Status.astype(int)) and np.array_equal(y,ya.loc[frame.index].outcome.astype(int))
    ogtt=clinic[['FBG=0','FBG=120']].apply(pd.to_numeric)
    assert ogtt.notna().all().all() and np.array_equal(y,(ogtt.iloc[:,0]>=6.1)|(ogtt.iloc[:,1]>=7.8))
    for left,right in [('HbAlc','HbA1c'),('Age','Age'),('BMI','BMI'),('Sex','Sex')]:
        np.testing.assert_allclose(clinic[left].astype(float),frame[right],rtol=0,atol=1e-12)
    np.testing.assert_allclose(marker.HbA1c.astype(float),h,rtol=0,atol=1e-12)
    m0=read(SRC/'hba1c_marker_values.csv').set_index('Patient_ID').loc[frame.index]
    np.testing.assert_array_equal(m0.outcome,y);np.testing.assert_allclose(m0.HbA1c,h,rtol=0,atol=1e-12)
    assert h.notna().all() and np.isfinite(h).all()
    foldmap=[]
    for i,s in enumerate(manifest['folds']):
        tr=set(s['train']);te=set(s['test'])
        assert tr.isdisjoint(te) and tr|te==set(range(len(y))) and len(s['inner'])==10
        for j in (0,5):
            vals=[]
            for v in s['inner'][j:j+5]:
                a,b=set(v['train']),set(v['valid']);assert a.isdisjoint(b) and a|b==tr;vals+=list(b)
            assert sorted(vals)==sorted(tr)
        for t in s['test']:foldmap.append((i//5+1,i%5+1,frame.index[t],int(y.iloc[t])))
    splits=pd.DataFrame(foldmap,columns=['repetition','fold','patient_id','outcome'])
    assert splits.groupby(['repetition','patient_id']).size().eq(1).all() and len(splits)==10*len(y)
    oof=read(SRC/'oof_detail.csv.gz');means=read(SRC/'oof_mean.csv.gz')
    matches=[]
    for a,k,o in archives():
        mask=(oof.algorithm==a)&(oof.strategy==NAMES[k])&(oof.objective==o)
        d=oof[mask];merged=d.merge(splits,validate='one_to_one')
        assert len(merged)==len(splits)
        m=means[(means.algorithm==a)&(means.strategy==NAMES[k])&(means.objective==o)].set_index('patient_id').loc[frame.index]
        np.testing.assert_allclose(d.groupby('patient_id').p.mean().loc[frame.index],m.p,atol=1e-14,rtol=0)
        # Delivery workbook uses shorter publication labels. IDs and the full score vector identify each exact route.
        sub=av[(av.algorithm==a)&(av.objective==o)]
        found=[name for name,g in sub.groupby('strategy') if len(g)==len(frame) and np.allclose(g.set_index('patient_id').loc[frame.index].p.astype(float),m.p,atol=2e-14,rtol=0)]
        assert found,(a,k,o)
        matches.append(dict(model=key(a,k,o),matched_workbook_strategy=' | '.join(found),records=len(d),participants=len(m),repetitions=10,folds=50,run=RUN.name))
    save(pd.DataFrame(matches),RECORDS/'ARCHIVE_MATCH.csv')
    for a,grid in GRID.items():assert grid==search[a.lower()+'_grid']
    for pkg,ver in search['software'].items():assert version(pkg)==ver
    manuscript = os.environ.get('LEG_MRI_REFERENCE_MANUSCRIPT')
    if manuscript:
        with ZipFile(manuscript) as doc:
            assert 'HbA1c (%)' in ''.join(ET.fromstring(doc.read('word/document.xml')).itertext())
    q1,med,q3=h.quantile([.25,.5,.75]);low=q1-1.5*(q3-q1);high=q3+1.5*(q3-q1)
    outside=(h<low)|(h>high)
    rawauc=measures(y.to_numpy(),h.to_numpy())[0]
    archived=read(SRC/'hba1c_marker.csv').iloc[0];assert abs(rawauc-archived.auc)<1e-14
    rows=[('Run',RUN.name),('Data / matrix',info['batch']+' / '+info['feature_version']),('Protocol',info['protocol_version']),('Unique participants',len(y)),('Dysglycemia',int(y.sum())),('NGT',int((y==0).sum())),('Original HbA1c column','clinic.xlsx / Sheet1 / HbAlc'),('Unit','%'),('Outcome','Diabetes_Status; fasting glucose >=6.1 or 120-minute glucose >=7.8 mmol/L'),('OGTT / workbook / CSV ID and label discrepancies',0),('HbA1c missing',int(h.isna().sum())),('Missing Age / Sex / BMI',str(frame[['Age','Sex','BMI']].isna().sum().tolist())),('Min / Q1 / median / Q3 / max',' / '.join(f'{v:g}' for v in (h.min(),q1,med,q3,h.max()))),('Distinct values',h.nunique()),('Descriptive Tukey lower / upper fences',f'{low:g} / {high:g}%'),('Measurements beyond fences',int(outside.sum())),('Values beyond fences (%)',', '.join(f'{v:g}' for v in sorted(h[outside]))),('Quality evidence','Spreadsheet and archived marker agree; laboratory calibration and repeat-assay records were unavailable.'),('Outer / inner seed',str(search['outer'][2])+' / '+str(search['inner'][2])),('Bootstrap seed / draws',f"{search['seed_bootstrap']} / {search['bootstrap_replicates']}"),('Original raw marker AUC',archived.auc),('Recomputed raw marker AUC',rawauc),('Archived model objectives matched',len(matches)),('Archived OOF records checked',len(matches)*len(splits))]
    save(pd.DataFrame(rows,columns=['check','finding']),RECORDS/'DATA_AUDIT.csv')
    save(pd.DataFrame({'Patient_ID':frame.index,'outcome':y.to_numpy(),'HbA1c_percent':h.to_numpy(),'outside_Tukey_fences':outside.to_numpy()}),RECORDS/'PARTICIPANT_AUDIT.csv')
    lowtext=', '.join(f'{v:g}%' for v in sorted(h[outside]))
    (OUT/'HbA1c_Data_Audit.md').write_text(f'''# HbA1c 数据核对

本批采用 {info['batch']} 的 {info['feature_version']}。冻结运行目录为 {RUN.name}。

- clinic.xlsx 中的 HbAlc 为原始列名。实测值与 model_data.csv、历史标志物表和已交付 OOF_PREDICTIONS.xlsx 逐人一致。HbA1c 单位为 %。
- {len(y)} 名受试者均有 HbA1c、Age、Sex、BMI。按既有 OGTT 定义核对全部标签，Dysglycemia {int(y.sum())} 人，NGT {int((y==0).sum())} 人。结局编码分别为 1 和 0。
- HbA1c 范围 {h.min():.1f}–{h.max():.1f}%，中位数 {med:g}%（Q1 {q1:g}%，Q3 {q3:g}%），共有 {h.nunique()} 个测量水平。Tukey 围栏为 {low:g}–{high:g}%，超出围栏的实测值为 {lowtext}。上述数值在各归档表一致，全部纳入。可核查的质量信息为记录一致性和单位，实验室复测及质控原始记录未随本批提供。
- 逐一核对 50 个外层划分和每折的 10 个内层训练／验证划分。外层训练与测试互斥，内层样本均来自相应外层训练集，每名受试者在每次外层重复恰有一条留出预测。
- 逐人核对 {len(matches)} 条既有模型路线的归档预测、结局和划分。交付工作簿与统计源表一致；预处理、软件版本、参数网格均取自本批封存代码与 search.json。
- 输入对应关系见 Records/PARTICIPANT_AUDIT.csv，各既有路线的对照见 Records/ARCHIVE_MATCH.csv。
''',encoding='utf-8-sig')
    print(f'Validated {len(y)} participants, {len(matches)} archived routes and all participant splits.',flush=True)
if __name__=='__main__':audit()
