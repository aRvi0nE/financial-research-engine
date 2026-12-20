"""Fold scheduling and directional selection, independent of entry/execution rules."""
from itertools import product
import pandas as pd
from .signal_study import (SignalPanel, forward_returns, directional_tests,
                           grid_selection, redundancy_filter)
from . import protocol


def parameter_grid(spec):
    return {f"p{i:03d}":dict(zip(spec.axes,v))
            for i,v in enumerate(product(*spec.axes.values()))}


def development_folds(index):
    first=index[0].ceil("D")+pd.DateOffset(years=protocol.INITIAL_YEARS)
    end=index[-1].floor("D")
    result=[]
    left=first
    while left<end:
        right=first+pd.DateOffset(months=(len(result)+1)*protocol.EVAL_MONTHS)
        if right>end:
            break
        result.append((left,right)); left=right
    if not result:
        raise ValueError("Insufficient full development folds.")
    return result


def select_fold(minute,panels,configs,spec,cutoff,out):
    """Recompute selection on pre-cutoff labels only; causal panels may be cached."""
    historical=minute.close.loc[minute.index<cutoff]
    fit={}; targets={}
    for r,p in panels.items():
        mask=p.signals.index<cutoff
        fit[r]=SignalPanel(p.signals.loc[mask],
                           None if p.target_deadline is None else p.target_deadline[mask])
        targets[r]=forward_returns(historical,fit[r].signals.index,
                                   spec.return_windows,fit[r].target_deadline)
    tests=directional_tests(fit,targets,block_days=spec.block_days,
                            n_boot=spec.n_boot,seed=spec.seed,alpha=spec.alpha,
                            min_direction_observations=spec.min_direction_observations)
    stats=dict(tests.attrs)
    for name in spec.axes:
        tests[name]=tests.candidate_id.map(lambda c:configs[c][name])
    plateaus=grid_selection(tests,spec,configs)
    members,corr=redundancy_filter(plateaus,fit,spec.correlation_threshold)
    tests.to_csv(out/"predictive_power.csv",index=False)
    plateaus.to_csv(out/"plateaus.csv",index=False)
    members.to_csv(out/"signal_groups.csv",index=False)
    corr.to_csv(out/"signal_correlations.csv")
    selected=members.loc[members.representative.eq(True)] if len(members) else members
    reps=list(zip(selected.representation,selected.candidate_id))
    return reps,dict(**stats,significant_comparisons=int(tests.significant_positive.sum()),
                     plateaus=len(plateaus),representatives=len(reps))
