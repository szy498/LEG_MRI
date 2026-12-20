"""Shared reading of immutable base fits and the 2.3 additions in the same fold."""
from revision_design import *

def display_strategy(directory,name):
    return guided(name) if directory.name=='XGB' and name in R_GROUPS else name

def fold_records(directory):
    records=[dict(row,strategy=display_strategy(directory,row['strategy'])) for row in read_json(directory/'models.json')]
    if directory.name in ('RF','XGB'):
        records+=read_json(directory/'v23/models.json')
    return records

def fold_inputs(directory):
    rows=[dict(row,strategy=display_strategy(directory,row['strategy'])) for row in read_json(directory/'chosen_inner_inputs.json.gz')]
    if directory.name in ('RF','XGB'):
        rows+=read_json(directory/'v23/chosen_inner_inputs.json.gz')
    return rows

def probabilities(directory,kind):
    def read(p):
        return pd.read_csv(p/(kind+'.csv.gz'),float_precision='round_trip',dtype={'patient_id':str})
    main=read(directory)
    if directory.name=='XGB':
        main['strategy']=main.strategy.map(lambda s:display_strategy(directory,s))
    if directory.name in ('RF','XGB'):
        return pd.concat([main,read(directory/'v23')],ignore_index=True)
    return main
