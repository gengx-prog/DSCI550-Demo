"""Bounded CPU continuation of frozen original boosters, with strict round checks."""
from copy import deepcopy
import lightgbm as lgb
from lightgbm.basic import _ConfigAliases


def continuation_parameters(parameters):
    params=deepcopy(parameters)
    for alias in _ConfigAliases.get('num_iterations'):params.pop(alias,None)
    if params.get('device_type')!='cpu' or params.get('deterministic') is not True or params.get('force_col_wise') is not True:
        raise ValueError('Require the inspected deterministic CPU/column-wise warm configuration')
    if params.get('objective')!='regression' or params.get('num_threads')!=8:
        raise ValueError('Require unchanged regression/eight-thread warm configuration')
    return params


class RoundBudgetGuard:
    before_iteration=True
    order=-100

    def __init__(self,rounds):self.rounds=rounds

    def __call__(self,env):
        if env.end_iteration-env.begin_iteration!=self.rounds:
            raise ValueError('Iteration alias overrode the declared additional-round budget')


def continue_booster(warm_path,matrix,labels,features,additional_rounds):
    if isinstance(additional_rounds,bool) or not isinstance(additional_rounds,int) or not 1<=additional_rounds<=50:
        raise ValueError('Require an explicit bounded additional-round count from1 to50')
    if matrix.ndim!=2 or matrix.shape[1]!=len(features) or matrix.dtype.name!='float32' or not matrix.flags.c_contiguous:
        raise ValueError('Require owned contiguous raw float32 tree inputs in the original feature order')
    if labels.shape!=(len(matrix),) or labels.dtype.name!='float32':
        raise ValueError('Require aligned unchanged raw float32 main labels')
    warm=lgb.Booster(model_file=str(warm_path));original=warm.current_iteration()
    if warm.feature_name()!=list(features) or warm.num_trees()!=original:
        raise ValueError('Warm regression feature order or tree count mismatch')
    params=continuation_parameters(warm.params)
    data=lgb.Dataset(matrix,label=labels,feature_name=list(features),params=params,free_raw_data=True)
    model=lgb.train(params,data,num_boost_round=additional_rounds,init_model=str(warm_path),
        keep_training_booster=False,callbacks=[RoundBudgetGuard(additional_rounds),lgb.log_evaluation(period=0)])
    if model.current_iteration()!=original+additional_rounds or model.num_trees()!=original+additional_rounds:
        raise ValueError('Actual continuation tree count differs from declared budget')
    if model.feature_name()!=warm.feature_name():raise ValueError('Continuation feature order changed')
    if model.dump_model(num_iteration=original)['tree_info']!=warm.dump_model()['tree_info']:
        raise ValueError('Original warm-tree prefix changed')
    return model
