"""Refresh only L3_tree inside mixed R14; keep stable S8 and Q76 neural signals."""
import numpy as np
from constants import KEYS
from mixture import add_large_mean
from feature_exposure import apply_adjustments
from source_rank_ensemble import fixed_rank_ensemble
from country_centering import adjust_country_dates
from canonical_source_exposure import adjust_complete_dates


def reference_swap_recipes(frame,feature_groups,legacy_trials,continuous_features,tree_columns,stable_column,neural_columns):
    sources=list(tree_columns)+[stable_column]+list(neural_columns)
    if len(tree_columns)!=2 or len(neural_columns)!=2 or len(set(sources))!=5:
        raise ValueError('Require two warm-tree outputs, stable S8 and two fixed Q76 neural outputs')
    required=list(dict.fromkeys(KEYS+['feature_country']+sources+continuous_features+[name for names in feature_groups.values() for name in names]))
    if frame.empty or any(name not in frame for name in required) or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Require complete unique aligned feature/prediction cross-sections')
    if not np.isfinite(frame[sources].to_numpy()).all():raise ValueError('Invalid component predictions')
    reference_name='H_L38_mean_300_50'
    if legacy_trials.get(reference_name)!=dict(source='L38_mean',feature_group='gain300',strength=.5):
        raise ValueError('Expected the unchanged original R14 recipe')
    ordered=frame.reset_index(drop=True).copy();ordered['_position']=np.arange(len(ordered))
    ordered=ordered.sort_values(KEYS,kind='stable').reset_index(drop=True)
    columns=list(dict.fromkeys(KEYS+['feature_country']+continuous_features+[name for names in feature_groups.values() for name in names]))
    work=ordered[columns].copy()
    # Match original source3/source14 arithmetic and all three ridge RHS columns.
    work['L3_tree']=ordered.groupby('date')[list(tree_columns)].rank(method='average',pct=True).mean(axis=1).to_numpy()
    work['L8_neural']=ordered[stable_column].to_numpy(dtype=np.float64)
    add_large_mean(work)
    apply_adjustments(work,feature_groups,legacy_trials,.1)
    work['_new_neural_mean']=fixed_rank_ensemble(ordered,{name:.5 for name in neural_columns})
    work['_R14_refresh']=work[reference_name].to_numpy()
    work['_raw']=fixed_rank_ensemble(work,{'_R14_refresh':.75,'_new_neural_mean':.25})
    work['_country']=adjust_country_dates(work,'_raw',.25,30)
    adjusted=adjust_complete_dates(work,continuous_features,'_country',(.5,),.1)[.5]
    values=dict(tree_mean=work['L3_tree'].to_numpy(),mixed_mean=work['L38_mean'].to_numpy(),reference=work[reference_name].to_numpy(),raw=work['_raw'].to_numpy(),adjusted=adjusted)
    positions=ordered['_position'].to_numpy();result={}
    for name,array in values.items():
        restored=np.empty(len(frame),dtype=np.float64);restored[positions]=array;result[name]=restored
    return result
