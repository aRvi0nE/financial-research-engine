"""Price-independent predictive association tests.

Extracted method from research/general/predictive.py: centered OLS influence,
aggregation by UTC day, circular block bootstrap, joint maximum statistic.
The old directional module is not replaced (preserves frozen caches).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _validate(X, Y):
    if not isinstance(X, pd.DataFrame) or not isinstance(Y, pd.DataFrame):
        raise TypeError("X and Y must be DataFrames on the same event index.")
    if not X.index.equals(Y.index):
        raise ValueError("Predictors and targets must have exactly the same event index.")
    if (not isinstance(X.index, pd.DatetimeIndex) or X.index.tz is None
            or X.index.hasnans or not X.index.is_monotonic_increasing
            or X.index.has_duplicates):
        raise ValueError("Use strictly increasing, timezone-aware event timestamps.")
    if not X.columns.is_unique or not Y.columns.is_unique or X.empty or Y.empty:
        raise ValueError("Predictor and target columns must be distinct and nonempty.")
    x = X.to_numpy(dtype=float)
    y = Y.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Supply finite values on a common, complete event sample.")
    return x, y, X.index.tz_convert("UTC")


def test_associations(X, Y, *, block_days, controls=None, n_boot=4999,
                      random_state=42, alpha=0.05):
    """Test positive slopes for all X columns against all Y columns jointly.

    X and Y are aligned DataFrames, one row per historical event.
    Target construction and availability are the caller's responsibility.
    controls: optional mapping predictor-column -> control-column in X.
    For each mapping, also test the predictor's partial OLS slope controlling
    for the nominated column. Both marginal and partial tests belong to one
    joint max-statistic family. Effects are in Y units per one sample SD of X.

    Undefined/constant/collinear hypotheses are explicitly marked NOT_TESTABLE,
    not silently accepted. Bootstrap uses the same resampled day indices for
    every hypothesis, preserving dependence across the parameter search.
    """
    if not isinstance(block_days, (int, np.integer)) or block_days < 1:
        raise ValueError("block_days must be a positive whole number of calendar days.")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 99:
        raise ValueError("Use at least 99 bootstrap draws.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    x, y, events = _validate(X, Y)
    n, m = x.shape
    if n < 3:
        raise ValueError("Too few common events.")
    days = (events.normalize() - events[0].normalize()).days.to_numpy()
    nd = int(days.max()) + 1
    if nd < 2 * block_days:
        raise ValueError("Too little calendar history for the requested block length.")
    controls = dict(controls or {})
    loc = {c: i for i, c in enumerate(X.columns)}
    for k, c in controls.items():
        if k not in loc or c not in loc or k == c:
            raise ValueError(f"Invalid control mapping: {k!r} -> {c!r}.")
    xc = x - x.mean(axis=0)
    sd = np.sqrt(np.mean(xc * xc, axis=0))
    good = np.isfinite(sd) & (sd > 0)
    z = np.divide(xc, sd, out=np.zeros_like(xc), where=good)
    yc = y - y.mean(axis=0)
    target_good = np.std(yc, axis=0) > 0
    q = y.shape[1]
    total = (m + len(controls)) * q
    daily = np.zeros((nd, total), dtype=float)
    rows = []
    effects = np.full(total, np.nan)

    def add(i, control=None):
        k = len(rows)
        model = "marginal" if control is None else "incremental"
        c = None if control is None else loc[control]
        for target in Y.columns:
            rows.append(dict(predictor=X.columns[i], target=target,
                             model=model, control=control, status="NOT_TESTABLE",
                             reason="constant predictor/target or collinear control"))
        if not good[i] or (c is not None and not good[c]):
            return
        a = z[:, i]
        b = yc
        if c is not None:
            v = z[:, c]
            vv = np.mean(v * v)
            # Frisch-Waugh-Lovell: partial slope and its OLS influence.
            a = a - v * (np.mean(a*v)/vv)
            b = yc - v[:, None] * (np.mean(v[:, None]*yc, axis=0)/vv)
        var = float(np.mean(a*a))
        # Standardized predictor; reject numerically collinear controls.
        if not np.isfinite(var) or var <= 1e-12:
            return
        effect = np.mean(a[:, None]*b, axis=0)/var
        influence = a[:, None]*(b-a[:, None]*effect)/var
        for j in np.flatnonzero(target_good):
            if np.isfinite(effect[j]) and np.isfinite(influence[:, j]).all():
                effects[k+j] = effect[j]
                np.add.at(daily[:, k+j], days, influence[:, j])
                rows[k+j]["status"] = "PENDING"
                rows[k+j]["reason"] = ""

    for i, name in enumerate(X.columns):
        add(i)
        if name in controls:
            add(i, controls[name])
    assert len(rows) == total
    valid = np.flatnonzero(np.isfinite(effects))
    result = pd.DataFrame(rows)
    result["effect_per_sd"] = effects
    for col in ("standard_error", "statistic", "adjusted_p"):
        result[col] = np.nan
    result["significant_positive"] = False
    result.attrs.update(observations=n, calendar_days=nd, block_days=int(block_days),
                        n_boot=int(n_boot), random_state=int(random_state), alpha=float(alpha),
                        planned_comparisons=total, tested_comparisons=0, family_p=None)
    if not len(valid):
        return result

    # Same centered daily scores and circular resampling as the prior
    # directional return test. Every comparison uses identical block draws.
    daily = daily[:, valid]
    daily -= daily.mean(axis=0)
    prefix = np.vstack([np.zeros((1, len(valid))),
                        np.cumsum(np.concatenate([daily, daily], axis=0), axis=0)])
    lengths = np.full(math.ceil(nd/block_days), block_days, dtype=int)
    lengths[-1] = nd - block_days*(len(lengths)-1)
    rng = np.random.default_rng(random_state)
    boot = np.empty((n_boot, len(valid)))
    for i in range(n_boot):
        pos = rng.integers(0, nd, size=len(lengths))
        boot[i] = (prefix[pos+lengths]-prefix[pos]).sum(axis=0)/n
    se = boot.std(axis=0, ddof=1)
    usable = np.isfinite(se) & (se > 0)
    result.loc[valid[~usable], "status"] = "NOT_TESTABLE"
    result.loc[valid[~usable], "reason"] = "degenerate bootstrap variance"
    if not usable.any():
        return result
    valid = valid[usable]
    se = se[usable]
    observed = effects[valid]/se
    null_max = (boot[:, usable]/se).max(axis=1)
    ordered = np.sort(null_max)
    p = (1+n_boot-np.searchsorted(ordered, observed, side="left"))/(n_boot+1)
    result.loc[valid, "status"] = "TESTED"
    result.loc[valid, "standard_error"] = se
    result.loc[valid, "statistic"] = observed
    result.loc[valid, "adjusted_p"] = p
    result.loc[valid, "significant_positive"] = (effects[valid]>0) & (p<alpha)
    result.attrs.update(tested_comparisons=int(len(valid)),
                        family_p=float((1+np.count_nonzero(null_max>=observed.max()))/(n_boot+1)))
    return result
