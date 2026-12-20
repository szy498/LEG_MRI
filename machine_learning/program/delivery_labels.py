"""Reader-facing input names and the complete participant-level OOF ranking."""
from revision_design import (
    C, Q, R, QR, QC, RC, FULL, IMAT, SMFF, PAIR_C, PAIR_I, TRIPLE,
    N1, N2, N3, COMPACT, OVERALL, HBC, HBQ, HBF, HBP, HBN,
    R_GROUPS, GUIDED, ORIGINAL_POOL, UPDATED_POOL, ROUTE_A, ROUTE_B,
)

INPUT_NAMES = {
    C: 'Clinical', Q: 'Quantitative', R: 'Radiomics',
    QR: 'Quantitative+Radiomics', QC: 'Quantitative+Clinical',
    RC: 'Radiomics+Clinical', FULL: 'Quantitative+Radiomics+Clinical',
    IMAT: 'Fixed IMAT-to-muscle+Clinical', SMFF: 'Fixed SMFF P25+Clinical',
    PAIR_C: 'Fixed two phenotypes+Clinical', PAIR_I: 'Fixed two phenotypes',
    TRIPLE: 'Fixed three phenotypes+Clinical', N1: 'Nested single phenotype+Clinical',
    N2: 'Nested two phenotypes+Clinical', N3: 'Nested three phenotypes+Clinical',
    COMPACT: 'Inner-selected parsimonious+Clinical', OVERALL: 'Inner-selected overall',
    HBC: 'Clinical+HbA1c', HBQ: 'Quantitative+Clinical+HbA1c',
    HBF: 'Quantitative+Radiomics+Clinical+HbA1c', HBP: 'Fixed two phenotypes+Clinical+HbA1c',
    HBN: 'Nested two phenotypes+Clinical+HbA1c', 'HbA1c only': 'HbA1c',
}

ROUTE_LABELS = {GUIDED: 'RF-guided', ORIGINAL_POOL: 'Base pool', UPDATED_POOL: 'Base + 3 nominations',
                ROUTE_A: 'Domain LASSO', ROUTE_B: 'Domain OOB'}


def strategy_label(value):
    base, sep, route = value.partition(' | ')
    name = INPUT_NAMES.get(base, base)
    return name + (' | ' + ROUTE_LABELS.get(route, route) if sep else '')


def ranking_route(algorithm, strategy):
    base, sep, route = strategy.partition(' | ')
    if sep:
        return ROUTE_LABELS[route]
    if algorithm == 'XGB' and (base in R_GROUPS or base == HBF):
        return 'Independent'
    if algorithm == 'LR' and base in R_GROUPS:
        return 'RF-guided'
    return 'Standard'


def model_ranking(master):
    """Rank all full-cohort probability models by the participant-averaged empirical AUC."""
    result = master.copy()
    result['input_strategy'] = result.strategy.map(lambda s: strategy_label(s.partition(' | ')[0]))
    result['panel_route'] = [ranking_route(a, s) for a, s in zip(result.algorithm, result.strategy)]
    result['inner_objective'] = result.objective.map({'auc': 'AUC', 'logloss': 'Log-loss'})
    result['algorithm'] = result.algorithm.replace({'XGB': 'XGBoost'})
    # A tied case/control pair contributes half a concordance. Equal empirical
    # AUCs can differ at the last floating-point bit despite identical pair counts.
    units = 2 * result.events * (result.n - result.events)
    empirical = (result.auc * units).round() / units
    result['rank'] = empirical.rank(method='min', ascending=False).astype(int)
    order = ['rank', 'brier', 'algorithm', 'input_strategy', 'panel_route', 'inner_objective']
    result = result.sort_values(order, kind='stable').reset_index(drop=True)
    first = ['rank', 'algorithm', 'input_strategy', 'panel_route', 'inner_objective', 'n',
             'events', 'auc', 'auc_low', 'auc_high', 'repeat_auc_mean', 'repeat_auc_sd',
             'accuracy', 'sensitivity', 'specificity', 'balanced_accuracy', 'brier',
             'logloss', 'calibration_intercept', 'calibration_slope', 'mean_train_test_gap']
    return result[first]
