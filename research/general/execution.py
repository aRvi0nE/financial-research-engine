"""Forecast-to-position mapping, self-financing execution, and daily equity."""
import numpy as np
import pandas as pd


def targets_from_scores(scores,position):
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=2 or not np.isfinite(scores).all() or (np.abs(scores)>1).any():
        raise ValueError("Invalid forecast matrix.")
    if scores.shape[1]==0:
        return np.zeros(len(scores))
    if position=="long_cash":
        return np.maximum(scores,0).mean(axis=1)
    if position=="long_short":
        return scores.mean(axis=1)
    raise ValueError("Unknown position policy.")


def simulate(times,prices,targets,forced_cash,spec, *, liquidate_end=True):
    """Self-financing execution with a fixed exposure multiplier.

    Input targets are unscaled and in [-1,1] (long/cash: [0,1]).
    Negative cash represents a loan; short-sale proceeds are held as cash.
    Charge financing over elapsed time before marking the asset to market.
    Liquidation is evaluated at observed closes, not intraminute prices.
    """
    t=pd.DatetimeIndex(times).as_unit("ns")
    prices=np.asarray(prices,dtype=float)
    target=np.asarray(targets,dtype=float)
    forced=np.asarray(forced_cash,dtype=bool)
    n=len(prices)
    lower=0 if spec.position=="long_cash" else -1
    if (n<2 or not t.is_monotonic_increasing or t.has_duplicates
        or len(t)!=n or target.shape!=(n,) or forced.shape!=(n,)
        or not np.isfinite(prices).all() or (prices<=0).any()
        or not np.isfinite(target).all() or (target<lower).any() or (target>1).any()):
        raise ValueError("Invalid execution data.")
    fees=spec.cost_per_side
    threshold=spec.position_threshold
    apr=spec.short_borrow_apr or 0
    long_apr=spec.long_borrow_apr or 0
    target=target*spec.exposure_multiplier
    maintenance=spec.maintenance_margin
    gross=np.r_[1.0,prices[1:]/prices[:-1]]
    elapsed=np.r_[0,np.diff(t.asi8)]/float(365*86400*10**9)
    cash,asset=1.0,0.0
    equity=np.empty(n)
    stopped=False
    liquidation=None
    financing=0.0
    long_financing=0.0
    uncovered=0.0
    for i in range(n):
        if stopped:
            equity[i]=cash
            continue
        if cash<0:
            interest=-cash*np.expm1(long_apr*elapsed[i])
            cash-=interest
            long_financing+=interest
        if asset<0:
            fee=-asset*apr*elapsed[i]
            cash-=fee
            financing+=fee
        asset*=gross[i]
        wealth=cash+asset
        borrowed=asset<0 or (cash<0 and asset>0 and spec.exposure_multiplier>1)
        if wealth<=0 or (borrowed and wealth<=maintenance*abs(asset)):
            closed=wealth-fees*abs(asset)
            uncovered=max(0.0,-closed)
            cash=max(0.0,closed)
            asset=0.0
            liquidation=t[i].isoformat()
            stopped=True
            equity[i]=cash
            continue
        force=forced[i] or (liquidate_end and i==n-1)
        desired=0.0 if force else target[i]
        diff=desired*wealth-asset
        if abs(diff)>=threshold*wealth or force:
            delta=diff/(1+fees*desired if diff>=0 else 1-fees*desired)
            wealth-=fees*abs(delta)
            asset=desired*wealth
            cash=wealth-asset
        equity[i]=wealth
    benchmark=prices/prices[0]/(1+fees)
    if liquidate_end: benchmark[-1]*=1-fees
    return equity,benchmark,dict(
        maintenance_liquidation=liquidation is not None,
        liquidation_time=liquidation,
        short_financing_paid_per_unit_initial=financing,
        long_financing_paid_per_unit_initial=long_financing,
        uncovered_loss_per_unit_initial=uncovered)


def daily_equity(times,equity,benchmark,first,end):
    t=pd.DatetimeIndex(times).as_unit("ns")
    expected=pd.date_range(first+pd.Timedelta(days=1),end,freq="D").as_unit("ns")
    day_ids=(t.asi8-first.as_unit("ns").value-1)//pd.Timedelta(days=1).value
    if (day_ids<0).any() or (day_ids>=len(expected)).any():
        raise RuntimeError("Observations outside evaluation interval.")
    frame=pd.DataFrame({"strategy":equity,"buy_and_hold":benchmark},index=day_ids)
    daily=frame.groupby(level=0).last().reindex(range(len(expected)))
    daily.index=expected
    missing=daily.isna().all(axis=1)
    if (daily.isna().any(axis=1)&~missing).any():
        raise RuntimeError("Inconsistent daily equity.")
    daily=daily.ffill().fillna(1.0)
    daily.index.name="day_end_utc"
    return daily,int(missing.sum())


def sharpe(equity,annualization=365.):
    a=np.asarray(equity,dtype=float)
    previous=np.r_[1.0,a[:-1]]
    # A ruined account has no defined subsequent percentage returns.
    if len(a)<2 or (previous<=0).any():
        return None
    r=a/previous-1
    sd=r.std(ddof=1)
    return float(np.sqrt(annualization)*r.mean()/sd) if sd>1e-12 else 0.0
