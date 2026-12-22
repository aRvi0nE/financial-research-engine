"""Shared absolute-correlation grouping."""
import numpy as np
import pandas as pd

def correlation_filter(X, threshold=0.8):
    """Complete-link absolute Pearson correlation; retain each cluster medoid.

    X contains only candidate forecast columns on the fitting observations.
    Ties are resolved by input column order, never predictive performance.
    """
    if X.shape[1] == 0:
        return [], pd.DataFrame(columns=["indicator", "group", "representative"]), pd.DataFrame()
    if not np.isfinite(X.to_numpy()).all() or (X.std(ddof=0) <= 0).any():
        raise ValueError("Undefined candidate correlations.")
    corr = X.corr()
    return group_correlation(corr,threshold)

def group_correlation(corr,threshold=0.8):
    """Same deterministic complete-link grouping for an existing Pearson matrix."""
    if corr.shape[1]==0:
        return [],pd.DataFrame(columns=["indicator","group","representative"]),corr
    if list(corr.index)!=list(corr.columns) or corr.columns.has_duplicates:
        raise ValueError("Invalid candidate correlation matrix.")
    a = np.clip(np.abs(corr.to_numpy()), 0, 1)
    if not np.isfinite(a).all():
        raise ValueError("Undefined candidate correlations.")
    groups = [(i,) for i in range(len(corr.columns))]
    while True:
        candidates = []
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                value = a[np.ix_(groups[i], groups[j])].min()
                if value >= threshold:
                    candidates.append((-value, groups[i], groups[j], i, j))
        if not candidates:
            break
        _, g, h, i, j = min(candidates)
        groups = sorted([k for n,k in enumerate(groups) if n not in (i,j)] + [tuple(sorted(g+h))])
    reps, members = [], []
    for group, g in enumerate(groups, 1):
        chosen = min(g, key=lambda i: (-a[i,list(g)].mean(), i))
        reps.append(corr.columns[chosen])
        members.extend({"indicator": corr.columns[i], "group": group,
                        "representative": i == chosen} for i in g)
    return reps, pd.DataFrame(members), corr
