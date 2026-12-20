"""Price-independent forecast correlation filtering and validation."""
import math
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
    a = np.clip(np.abs(corr.to_numpy()), 0, 1)
    if not np.isfinite(a).all():
        raise ValueError("Undefined candidate correlations.")
    groups = [(i,) for i in range(len(X.columns))]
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
        reps.append(X.columns[chosen])
        members.extend({"indicator": X.columns[i], "group": group,
                        "representative": i == chosen} for i in g)
    return reps, pd.DataFrame(members), corr


def equal_weight_score(train, evaluation):
    """Equal-weight average of training-standardized continuous indicators."""
    centre = train.mean()
    scale = train.std(ddof=0)
    if (scale<=0).any():
        raise ValueError("Constant selected indicator.")
    return ((train-centre)/scale).mean(axis=1), ((evaluation-centre)/scale).mean(axis=1)


def calibrate(train_score, train_target, evaluation_score):
    """Fit one nonnegative slope + intercept on training; predict RMS ratio."""
    x = np.asarray(train_score, dtype=float)
    y = np.asarray(train_target, dtype=float)
    v = np.mean((x-x.mean())**2)
    slope = max(0., float(np.mean((x-x.mean())*(y-y.mean()))/v)) if v>0 else 0.
    intercept = float(y.mean()-slope*x.mean())
    return np.maximum(0., intercept+slope*np.asarray(evaluation_score, dtype=float))


def paired_block_test(improvements, *, block_days, n_boot, seed, alpha):
    """Positive mean paired loss reduction; joint max correction across columns.

    All columns must have the same finite event rows. Use centered event
    scores aggregated by UTC day and the shared circular block bootstrap.
    """
    a = improvements.to_numpy(dtype=float)
    if not np.isfinite(a).all() or not len(a):
        raise ValueError("Missing or non-finite forecast comparisons.")
    ix = improvements.index
    days = (ix.normalize()-ix[0].normalize()).days.to_numpy()
    nd = int(days.max())+1
    if nd < 2*block_days:
        raise ValueError("Insufficient validation history for block bootstrap.")
    observed = a.mean(axis=0)
    daily = np.zeros((nd,a.shape[1]))
    np.add.at(daily, days, a-observed)
    prefix = np.vstack([np.zeros((1,a.shape[1])),
                        np.cumsum(np.vstack([daily,daily]),axis=0)])
    sizes = np.full(math.ceil(nd/block_days),block_days,dtype=int)
    sizes[-1] = nd-block_days*(len(sizes)-1)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot,a.shape[1]))
    for i in range(n_boot):
        starts = rng.integers(0,nd,len(sizes))
        boot[i] = (prefix[starts+sizes]-prefix[starts]).sum(axis=0)/len(a)
    se = boot.std(axis=0,ddof=1)
    valid = np.isfinite(se)&(se>0)
    p = np.full(a.shape[1],np.nan)
    if valid.any():
        top = (boot[:,valid]/se[valid]).max(axis=1)
        obs = observed[valid]/se[valid]
        p[valid] = (1+(top[:,None]>=obs).sum(axis=0))/(n_boot+1)
    return pd.DataFrame({"mean_loss_reduction": observed, "adjusted_p": p,
                         "significant": (observed>0)&(p<alpha)},
                        index=improvements.columns)
