"""Development-only binary signal screen, using the original statistical modules.

The supplied strategy declares its own frequencies and ordered parameter sweeps.
Target durations, sampling, and statistical settings are inputs. This is the
fixed (not adaptively expanded) grid version of the original Donchian protocol.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from research import cusum, sampling, predictive_power
from .forecasts import candidate_bank, event_matrix
from .selection import identify_plateaus, cluster

KEYS = ["representation", "parameter", "return_horizon_days"]


def run_fixed_grid_screen(prices, spec, out, *, horizons, calibration_fraction,
                          adaptive_days, cusum_span, cusum_threshold,
                          n_boot, random_state, alpha, min_plateau,
                          correlation_threshold, time_builder=None, sampler=None, real_clock=None,
                          alternative="greater"):
    """Run on a caller-supplied DEVELOPMENT PREFIX only; no backtest/holdout.

    Binary +/-1 forecasts and a fixed cross-product of horizons and ordered
    sweeps. Reuse the original binary bootstrap, plateau and redundancy rules.
    """
    if alternative not in ("greater", "two-sided"):
        raise ValueError("alternative must be 'greater' or 'two-sided'.")
    horizons = tuple(horizons)
    if not horizons or len(set(horizons)) != len(horizons) or any(
        not isinstance(h, (int, np.integer)) or h <= 0 for h in horizons
    ):
        raise ValueError("Provide unique positive integer calendar-day horizons.")
    if spec.reference_forecast is not None or any(s.return_horizon_days is not None for s in spec.sweeps):
        raise ValueError("Use the appropriate matched-horizon/reference-gated engine instead.")
    if not (0 < alpha < 1 and n_boot >= 2 and min_plateau >= 1 and 0 <= correlation_threshold <= 1):
        raise ValueError("Invalid testing/selection settings.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bank = candidate_bank(spec)
    if sampler is None:
        ranking, bars = sampling.rank_sampling(
            prices, frequencies=spec.frequencies, calibration_fraction=calibration_fraction,
            adaptive_days=adaptive_days, return_bars=True, time_builder=time_builder)
    else:
        if time_builder is not None:
            raise ValueError("A custom sampler owns its bar construction.")
        ranking, bars = sampler(prices, frequencies=spec.frequencies,
            calibration_fraction=calibration_fraction, adaptive_days=adaptive_days,
            return_bars=True)
    ranking.to_csv(out/"sampling_ranking.csv", index=False)
    print("Selected sampling:", ranking.attrs["selected_methods"], flush=True)
    print("Selected bar counts:", {r: len(b) for r,b in bars.items()}, flush=True)
    events = cusum.generate_events(
        prices, span=cusum_span, threshold=cusum_threshold,
        start=ranking.attrs["calibration_end"], end=ranking.attrs["evaluation_end"])
    print(f"{len(events):,} CUSUM events before forecast/target eligibility", flush=True)
    X = event_matrix(bars, events, spec, bank)
    del bars
    price_times = pd.DatetimeIndex(prices.timestamp).as_unit("ns")
    all_times = pd.DatetimeIndex(events.timestamp).as_unit("ns")
    if (price_times.get_indexer(all_times) < 0).any():
        raise ValueError("CUSUM events must be observed source close timestamps.")
    # Keep exactly the legacy common endpoint intersection; diagnose losses
    # without shifting labels to some other time or filling missing prices.
    available = pd.DataFrame(
        {f"exact_{h}d": price_times.get_indexer(all_times+pd.Timedelta(days=h)) >= 0
         for h in horizons}, index=all_times)
    available["all_exact"] = available.all(axis=1)
    available["initialized"] = available.index.isin(X.index)
    available["common"] = available.all_exact & available.initialized
    eligible = available.index[available.common]
    if real_clock is not None:
        real_clock = pd.DatetimeIndex(real_clock).as_unit("ns")
        if (len(real_clock) != len(price_times) or real_clock.tz is None or
            not real_clock.is_monotonic_increasing or real_clock.has_duplicates):
            raise ValueError("Invalid source timestamp mapping.")
        actual_events=real_clock[price_times.get_indexer(all_times)]
        # Persist an auditable real timestamp / native row mapping for every event.
        coverage=available.copy()
        coverage.insert(0,"source_row",price_times.get_indexer(all_times)+1)
        coverage.insert(0,"source_timestamp",actual_events)
        coverage.to_csv(out/"event_coverage.csv",index_label="sequence_clock")
        years=actual_events.year
    else:
        years=available.index.year
    annual = available.assign(cusum=1).groupby(years).sum()
    annual.index.name = "year_utc"
    annual.to_csv(out/"event_coverage_by_year.csv")
    X = X.loc[eligible]
    X.index.name = "timestamp"
    if not np.isin(X.to_numpy(), [-1, 1]).all():
        raise ValueError("This fixed-grid screen accepts binary +/-1 forecasts only.")
    Xtest = X.loc[:, X.nunique(axis=0) > 1]
    full = pd.DataFrame(
        [(r,cid,h) for r in spec.frequencies for cid in bank for h in horizons],
        columns=KEYS)
    allowed = np.asarray([spec.parameter_allowed(r, bank[c]["value"])
                          if spec.parameter_allowed else True
                          for r,c in zip(full.representation, full.parameter)])
    full["status"] = [
        "INELIGIBLE_PARAMETER" if not ok else
        "UNAVAILABLE_REPRESENTATION" if r not in ranking.attrs["selected_methods"] or
        ranking.attrs["selected_methods"][r] is None else
        "NO_INITIALIZED_FORECAST" if (r,c) not in X.columns else
        "CONSTANT_OR_NO_COMMON_EVENTS" if (r,c) not in Xtest.columns else
        "NOT_TESTED"
        for ok,r,c in zip(allowed,full.representation,full.parameter)]
    day_clock=X.index-pd.Timedelta(nanoseconds=1) if real_clock is not None else X.index
    ndays = int((day_clock[-1].normalize()-day_clock[0].normalize()).days) + 1 if len(day_clock) else 0
    info = dict(strategy=spec.name, strategy_version=spec.version,
                stage="development_fixed_grid", holdout_evaluated=False,
                statistical_alternative=alternative,
                horizons_days=list(horizons), calibration_fraction=calibration_fraction,
                adaptive_days=adaptive_days, cusum_span=cusum_span,
                cusum_threshold=cusum_threshold, bootstrap_draws=n_boot,
                seed=random_state, block_days=2*max(horizons), alpha=alpha,
                minimum_plateau_points=min_plateau,
                absolute_correlation_threshold=correlation_threshold,
                sampling=ranking.attrs, planned_comparisons=int(allowed.sum()),
                observations=int(len(X)), cusum_events=int(len(all_times)),
                common_exact_endpoints=int(available.all_exact.sum()),
                initialized_events=int(available.initialized.sum()),
                exact_endpoints_by_horizon={str(h):int(available[f"exact_{h}d"].sum()) for h in horizons},
                family_p=None, tested_comparisons=0, significant=0, plateaus=0,
                representatives=0, selected_signals=[], status="INSUFFICIENT_DATA",
                reason=None)
    if real_clock is not None:
        info["day_unit"]="market_day_equivalent"
    else:
        info["day_unit"]="calendar_day"
    print(f"{len(X):,} common initialized events with every exact target", flush=True)
    print("Exact endpoints:", info["exact_endpoints_by_horizon"], flush=True)
    results = pd.DataFrame(columns=KEYS+["bullish_mean_pct","bearish_mean_pct","effect_pct","adjusted_p"])
    if not len(X) or not Xtest.shape[1]:
        info["reason"] = "No complete common events or nonconstant signals."
    elif ndays < 4*max(horizons):
        info["reason"] = "Too few calendar days for the frozen block bootstrap."
    else:
        print(f"Testing {Xtest.shape[1]*len(horizons):,} comparisons with {2*max(horizons)}-day blocks...",flush=True)
        try:
            tested, used = predictive_power.run_test(
                prices,Xtest,horizons=horizons,n_boot=n_boot,
                random_state=random_state,return_events=True,right_closed_days=real_clock is not None,
                alternative=alternative)
        except ValueError as exc:
            if str(exc) not in ("Insufficient history for block bootstrap.","Degenerate bootstrap variance."):
                raise
            info["reason"] = str(exc)
        else:
            if not used.equals(Xtest.index):
                raise RuntimeError("The statistical test changed the common event set.")
            info.update(family_p=float(tested.attrs["family_p"]),
                        tested_comparisons=len(tested),status="TESTED")
            results = tested.rename(columns={"lookback":"parameter","difference_pct":"effect_pct"})
    full=full.merge(results,how="left",on=KEYS,validate="one_to_one")
    tested_mask=full.adjusted_p.notna()
    full.loc[tested_mask,"status"]="TESTED"
    full["sweep"]=full.parameter.map(lambda c:bank[c]["sweep"])
    full["parameter_label"]=full.parameter.map(lambda c:bank[c]["label"])
    full["parameter_coordinate"]=full.parameter.map(lambda c:bank[c]["coordinate"])
    counts=Xtest.apply(lambda x:int((x==1).sum()),axis=0).to_dict()
    full["bullish_count"]=[counts.get((r,c),np.nan) if ok else np.nan
                           for ok,r,c in zip(tested_mask,full.representation,full.parameter)]
    full["bearish_count"]=np.where(tested_mask,len(X)-full.bullish_count,np.nan)
    full["eligible"]=tested_mask & (full.adjusted_p<alpha) & (full.effect_pct>0)
    # A two-sided rejection in the opposite direction must not be used to
    # select plateaus for this strategy's declared orientation.
    if alternative == "two-sided":
        full["significant_opposite"] = tested_mask & (full.adjusted_p<alpha) & (full.effect_pct<0)
        info["significant_opposite"] = int(full.significant_opposite.sum())
        info["significant_either_direction"] = int(full.eligible.sum()) + info["significant_opposite"]
    # NaN p-values remain explicitly untestable in the output.
    plateaus=identify_plateaus(full,spec,bank,horizons=horizons,alpha=alpha,min_plateau=min_plateau)
    reps, membership, corr=cluster(plateaus,Xtest,bank,spec.frequencies,
                                  correlation_threshold=correlation_threshold)
    info.update(significant=int(full.eligible.sum()),plateaus=len(plateaus),
                representatives=len(reps),selected_signals=[
                    dict(representation=r,parameter=bank[c]["label"],candidate_id=c)
                    for r,c in reps])
    full.to_csv(out/"predictive_power_results.csv",index=False)
    pd.DataFrame(plateaus,columns=["representation","return_horizon_days","sweep",
        "first_parameter","last_parameter","significant_grid_points",
        "midpoint_coordinate","selected_parameter","candidate_id"]).to_csv(out/"plateaus.csv",index=False)
    pd.DataFrame(membership,columns=["group","representation","candidate_id","sweep",
        "parameter","representative"]).to_csv(out/"correlation_groups.csv",index=False)
    corr.to_csv(out/"correlation_matrix.csv")
    if reps:
        rep_signals=Xtest.loc[:,reps].copy()
        rep_signals.columns=[f"{r}/{bank[c]['label']}" for r,c in reps]
        if real_clock is not None:
            rep_signals.index=real_clock[price_times.get_indexer(rep_signals.index)]
            rep_signals.index.name="timestamp"
        rep_signals.to_csv(out/"selected_event_forecasts.csv")
    (out/"screen_summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    return info, full, plateaus
