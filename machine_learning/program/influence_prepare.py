"""Rebuild only training partitions affected by the original physiological Cook's D exclusion."""
from screening import *
from selection import bank

def trim_split(split,removed):
    return {key:[idx for idx in values if idx!=removed] for key,values in split.items() if key in ('train','test','valid')}

def reduced_partition(root,i):
    data,fields=root_data(root)
    originals=read_json(root/'01_protocol/splits.json')['folds'][i]
    removed=data.index[data.Patient_ID.eq(COOK_ID)].tolist()
    if not removed:return data,fields,originals,None,None
    case=removed[0]
    split=trim_split(originals,case)
    split['inner']=[trim_split(row,case) for row in originals['inner']]
    return data,fields,originals,split,case

def prepare(task):
    root,i=task;root=Path(root);fold=foldname(i)
    dest=root/'07_influence_refit'/fold;dest.mkdir(parents=True,exist_ok=True)
    data,fields,original,split,case=reduced_partition(root,i)
    changed=case in original['train']
    write_json(dest/'split.json',dict(excluded=COOK_ID,training_changed=changed,split=split))
    if changed:
        entries=tags(split);qbank=[]
        with threadpool_limits(limits=1):
            for (tag,tr,va),(_,old_tr,_) in zip(entries,tags(original)):
                source=root/'03_selection'/fold/(tag+'.json.gz')
                here=dest/('selection_'+tag+'.json.gz')
                if case in old_tr and not here.exists():
                    snapshot(here,bank(data,fields,tr,with_imaging_only=False,with_grouped=False))
                obj=read_json(here if case in old_tr else source)
                qbank.append(quantitative_inputs(obj,(QC,)))
            for j,((tag,tr,va),(_,old_tr,_)) in enumerate(zip(entries,tags(original))):
                path=dest/('quantitative_'+tag+'.json.gz')
                if path.is_file():continue
                frozen=read_json(root/'03_quantitative_baselines'/fold/(tag+'.json.gz'))
                if case not in old_tr:
                    chosen=frozen['models']['RF']['auc'][QC];children=frozen['internal_folds']
                else:
                    children=split['inner'] if j==0 else [trim_split(s,case) for s in frozen['internal_folds']]
                    children_banks=qbank[1:] if j==0 else [quantitative_child_bank(data,c['train'],fields['Q'],(QC,)) for c in children]
                    chosen=fit_q_baselines(data,{'features':fields['Q']+CLIN},children,children_banks,qbank[j],
                                           algorithms=['RF'],groups=(QC,),auc_only=True)['RF']['auc'][QC]
                snapshot(path,dict(model=chosen,train=tr,valid=va,internal_folds=children,reused=case not in old_tr))
    write_json(dest/'prepared.json',dict(training_changed=changed))
    return i

def prepare_all(root,workers):
    root=Path(root);data,_=root_data(root);out=root/'07_influence_refit'
    included=COOK_ID in set(data.Patient_ID)
    write_json(out/'status.json',dict(patient_id=COOK_ID,applicable=included,full_n=len(data),comparison_n=len(data)-int(included),
        source='Caller-supplied prespecified exclusion',
        status='prespecified subject present' if included else 'not applicable: prespecified subject absent'))
    if included:
        parallel(root,workers,prepare,'既有高影响个体删除后重建训练分区',lambda i:(out/foldname(i)/'prepared.json').exists())

if __name__=='__main__':prepare_all(sys.argv[1],int(sys.argv[2]))
