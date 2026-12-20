"""Chronological development-only validation of the Hawkes research process."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from research.general import protocol as p
from research.general.association import test_associations
from research.general.forecast_validation import (
    correlation_filter, equal_weight_score, calibrate, paired_block_test)
from research.hawkes_study import _report, _load_training, BLOCK_DAYS
from research.hawkes_plateaus import identify_plateaus
from research.volatility_targets import HORIZONS, BASELINE_DAYS, RETURN_MINUTES
from strategies.hawkes_volatility import HALF_LIVES, parameter_grid


def _configuration_data():
    configs = []
    controls = {}
    for f,a,h in parameter_grid():
        name = f"hawkes|{f}|{a}d|{h}"
        raw = f"range|{f}|{a}d"
        configs.append((name,raw,f,a,h))
        controls[name] = raw
    return configs, controls


def _candidates(report):
    """Same rectangular plateau/midpoint rule as the plotting stage."""
    plateaus = identify_plateaus(report)
    result = {}
    for horizon in HORIZONS:
        selected = {f"hawkes|{row.candle}|{row.selected_atr_days}d|{row.selected_half_life}"
                    for row in plateaus.loc[plateaus.future_window==horizon].itertuples()}
        result[horizon] = [name for name, *_ in _configuration_data()[0] if name in selected]
    return result


def ewma_baselines(close, events):
    """RMS exponential average of past squared 5-minute log returns.

    Same 5-minute phase and prior 14-day RMS denominator as the target.
    Half-life grid is identical to the Hawkes half-life grid, regardless
    of original Hawkes candle size. Never use future observations.
    """
    k = RETURN_MINUTES
    lookback = int(pd.Timedelta(days=BASELINE_DAYS)/pd.Timedelta(minutes=k))
    pos = close.index.get_indexer(events)
    if (pos<0).any():
        raise ValueError("Cached event not on original minute grid.")
    values = np.log(close.to_numpy(dtype=float))
    out = np.full((len(events),len(HALF_LIVES)),np.nan)
    for phase in range(k):
        rows = np.flatnonzero(pos%k == phase)
        q = (pos[rows]-phase)//k
        if not len(rows):
            continue
        prices = values[phase::k]
        returns = np.diff(prices,prepend=np.nan)
        sq = returns*returns
        valid = np.isfinite(sq)
        sums = np.r_[0.,np.cumsum(np.where(valid,sq,0.))]
        count = np.r_[0,np.cumsum(valid,dtype=np.int64)]
        if (q<lookback).any():
            raise ValueError("Cached event lacks full past volatility window.")
        past = sums[q+1]-sums[q+1-lookback]
        ok = (count[q+1]-count[q+1-lookback] == lookback)&(past>0)
        if not ok.all():
            raise ValueError("Cached event lacks the original complete past-volatility target denominator.")
        denom = np.sqrt(past/lookback)
        s = pd.Series(sq)
        for j,h in enumerate(HALF_LIVES):
            hl = pd.Timedelta(h)/pd.Timedelta(minutes=k)
            smoothed = s.ewm(halflife=float(hl),adjust=True,ignore_na=False).mean().to_numpy()
            out[rows,j] = np.sqrt(smoothed[q])/denom
    if not np.isfinite(out).all():
        raise ValueError("Invalid EWMA benchmark.")
    return pd.DataFrame(out,index=events,columns=HALF_LIVES)


def _cached(folder):
    summary = json.loads((folder/"summary.json").read_text())
    if summary.get("holdout_analysed") is not False:
        raise ValueError("Expected development-only Hawkes results.")
    if (summary["block_days"] != BLOCK_DAYS or summary["n_boot"] != p.N_BOOT
            or summary["random_state"] != p.RANDOM_STATE or summary["alpha"] != p.ALPHA):
        raise ValueError("Cached statistical protocol differs from current settings.")
    x = pd.read_csv(folder/"predictors.csv",index_col="timestamp",parse_dates=True)
    y = pd.read_csv(folder/"targets.csv",index_col="timestamp",parse_dates=True)
    for frame in (x,y):
        frame.index = pd.to_datetime(frame.index,utc=True)
    configs, controls = _configuration_data()
    if (not x.index.equals(y.index) or x.index.has_duplicates or
            not x.index.is_monotonic_increasing or len(x)!=summary["common_events"]
            or set(x.columns)!=set(controls)|set(controls.values())
            or list(y.columns)!=list(HORIZONS)
            or not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all()):
        raise ValueError("Cached predictors/targets do not match the saved protocol.")
    return summary,x,y,configs,controls


def _filter(candidates, x, fold, out):
    """Save per-horizon correlation/membership; return retained names."""
    reps = {}
    members = []
    for h in HORIZONS:
        chosen, group, corr = correlation_filter(x[candidates[h]],p.CORRELATION)
        reps[h] = chosen
        group.insert(0,"future_window",h)
        group.insert(0,"fold",fold)
        members.append(group)
        if not corr.empty:
            corr.to_csv(out/f"correlation_{fold}_{h}.csv")
    return reps,pd.concat(members,ignore_index=True)


def run_validation(folder, source=None):
    folder = Path(folder)
    summary,x,y,configs,controls = _cached(folder)
    out = folder/"validation"
    out.mkdir(exist_ok=True)
    original = summary["training"]
    cutoff = pd.to_datetime(original["exclusive_cutoff"],utc=True)
    observed,boundary = _load_training(source or summary["source"],cutoff=cutoff)
    if (len(observed)!=original["rows"] or observed.index[0]!=pd.to_datetime(original["start"],utc=True)
            or observed.index[-1]!=pd.to_datetime(original["end"],utc=True)
            or boundary!=cutoff):
        raise ValueError("Training source does not match the cached study.")
    # Full-development correlation audit (NOT used to select validation folds).
    candidates = _candidates(pd.read_csv(folder/"predictive_power.csv"))
    reps, members = _filter(candidates,x,"full_training",out)
    members.to_csv(out/"correlation_groups.csv",index=False)
    for h in HORIZONS:
        print(f"{h}: {len(candidates[h])} plateau midpoints -> {len(reps[h])} indicators",flush=True)
    print("Preparing causal EWMA benchmarks...",flush=True)
    close = observed.close.reindex(pd.date_range(observed.index[0],observed.index[-1],freq="1min"))
    del observed
    bench = ewma_baselines(close,x.index)
    del close

    # As in the Donchian full walk-forward: four years of initial history,
    # followed by complete six-month folds. All horizons use same event rows.
    first = pd.to_datetime(original["start"],utc=True).ceil("D")+pd.DateOffset(years=p.INITIAL_YEARS)
    longest = max(pd.Timedelta(h) for h in HORIZONS)
    if not (x.index+longest<cutoff).all():
        raise ValueError("Cached targets extend past the original training cutoff.")
    predictions,selection,fold_rows = [],[],[]
    fold = 1
    while True:
        left = first+pd.DateOffset(months=(fold-1)*p.EVAL_MONTHS)
        right = first+pd.DateOffset(months=fold*p.EVAL_MONTHS)
        if right>cutoff:
            break
        train = x.index+longest<left
        evaluation = (x.index>=left)&(x.index+longest<right)
        if not train.any() or not evaluation.any():
            raise ValueError(f"No fitting/evaluation events for fold {fold}.")
        xt,yt = x.loc[train],y.loc[train]
        xe,ye = x.loc[evaluation],y.loc[evaluation]
        bt,be = bench.loc[train],bench.loc[evaluation]
        print(f"Fold {fold}: fit through {left.date()} | evaluate to {right.date()} "
              f"({len(xt)} fitting, {len(xe)} evaluation events)",flush=True)
        tests = test_associations(xt,yt,controls=controls,block_days=BLOCK_DAYS,
                                  n_boot=p.N_BOOT,random_state=p.RANDOM_STATE,alpha=p.ALPHA)
        chosen = _candidates(_report(tests,configs))
        kept,groups = _filter(chosen,xt,str(fold),out)
        selection.append(groups)
        frame = pd.DataFrame(index=xe.index)
        frame["fold"] = fold
        for h in HORIZONS:
            # Choose EWMA half-life on fitting data only, same calibration
            # form as the equal-weight Hawkes model; no trading weights.
            candidates_b = []
            for j,hl in enumerate(HALF_LIVES):
                pred = calibrate(bt[hl],yt[h],bt[hl])
                mse = float(np.mean((yt[h].to_numpy()-pred)**2))
                candidates_b.append((mse,j,hl))
            _,_,hl = min(candidates_b)
            baseline = calibrate(bt[hl],yt[h],be[hl])
            names = kept[h]
            if names:
                score_t, score_e = equal_weight_score(xt[names],xe[names])
                forecast = calibrate(score_t,yt[h],score_e)
            else:
                # A failed selection is a genuine failed research attempt.
                # Use conventional forecast, never drop that fold/horizon.
                forecast = baseline.copy()
            actual = ye[h].to_numpy()
            frame[f"actual_{h}"] = actual
            frame[f"hawkes_{h}"] = forecast
            frame[f"ewma_{h}"] = baseline
            fold_rows.append(dict(fold=fold,fit_end=left.isoformat(),eval_end=right.isoformat(),
                                  future_window=h,events=len(actual),n_midpoints=len(chosen[h]),
                                  n_retained=len(names),ewma_half_life=hl,
                                  hawkes_mse=float(np.mean((actual-forecast)**2)),
                                  ewma_mse=float(np.mean((actual-baseline)**2)),
                                  fallback=not bool(names)))
            print(f"  {h}: {len(chosen[h])} -> {len(names)} | EWMA {hl}"+
                  (" | no plateau; EWMA fallback" if not names else ""),flush=True)
        predictions.append(frame)
        fold+=1
    if not predictions:
        raise ValueError("No complete chronological validation folds.")
    joined = pd.concat(predictions).sort_index()
    if joined.index.has_duplicates:
        raise RuntimeError("Overlapping validation events.")
    losses = pd.DataFrame(index=joined.index)
    results = []
    fold_results = pd.DataFrame(fold_rows)
    for h in HORIZONS:
        a = joined[f"actual_{h}"]
        loss_h = (a-joined[f"hawkes_{h}"])**2
        loss_b = (a-joined[f"ewma_{h}"])**2
        losses[h] = loss_b-loss_h
        results.append(dict(future_window=h,events=len(a),hawkes_mse=float(loss_h.mean()),
                            ewma_mse=float(loss_b.mean()),
                            folds_with_hawkes=int((~fold_results.loc[fold_results.future_window==h,"fallback"]).sum())))
    test = paired_block_test(losses,block_days=BLOCK_DAYS,n_boot=p.N_BOOT,
                             seed=p.RANDOM_STATE,alpha=p.ALPHA)
    report = pd.DataFrame(results).set_index("future_window").join(test)
    report["verdict"] = np.where(report.folds_with_hawkes==0,"NO_QUALIFYING_PLATEAU",
                                 np.where(report.significant,"HAWKES_IMPROVES_EWMA",
                                          "NO_SUFFICIENT_EVIDENCE"))
    report.to_csv(out/"forecast_comparison.csv")
    joined.to_csv(out/"validation_forecasts.csv")
    pd.concat(selection,ignore_index=True).to_csv(out/"fold_correlation_groups.csv",index=False)
    fold_results.to_csv(out/"fold_results.csv",index=False)
    print(report.to_string(),flush=True)
    print("Reserved test partition not opened. Results:",out.resolve(),flush=True)
    return out
