"""Generic one-position-per-sleeve OHLC execution; no indicator or session logic."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BarrierSettings:
    cost_per_side: float = .00105
    short_borrow_apr: float = .06
    maintenance: float = .10
    allow_short: bool = True

    def __post_init__(self):
        if not (0 <= self.cost_per_side < 1 and self.short_borrow_apr >= 0
                and 0 < self.maintenance < 1):
            raise ValueError("Invalid execution costs/margin.")


def session_trades(minute, signals, initial_dist, trailing_dist, *, settings):
    """Simulate one complete flat-to-flat session, beginning with unit equity.

    minute: consecutive completed minute OHLC rows, ending at mandatory close.
    signals and initial_dist indexed at signal-information availability.
    trailing_dist indexed at stop-update availability; missing = no update.
    Entry at the next minute open; stops evaluated against that minute's OHLC.
    Existing stop is evaluated before any end-of-minute trailing update.
    """
    t=minute.index
    if len(t)<2 or not (np.diff(t.asi8)==60_000_000_000).all():
        raise ValueError("Execution requires a complete minute session.")
    # A row's open occurs at its completion timestamp minus one minute.
    decision=t-pd.Timedelta("1min")
    sig=signals.reindex(decision,fill_value=0).to_numpy(dtype=float)
    initial=initial_dist.reindex(decision).to_numpy(dtype=float)
    trail=(trailing_dist.reindex(t).to_numpy(dtype=float) if trailing_dist is not None
           else np.full(len(t),np.nan))
    o,h,l,c=minute[["open","high","low","close"]].to_numpy(dtype=float).T
    cash=1.; qty=0.; records=[]
    stop=peak=entry=entry_fee=borrow=starting=np.nan
    last_close=np.nan; entry_time=None
    fee=settings.cost_per_side

    def close_trade(i,price,reason,when):
        nonlocal qty,cash
        direction=int(np.sign(qty))
        exit_fee=abs(qty)*price*fee
        cash+=qty*price-exit_fee
        # A sleeve can lose its entire allocation on an adverse gap.
        cash=max(0.,cash)
        records.append(dict(entry_time=entry_time,exit_time=when,direction=direction,
                            entry_price=entry,exit_price=float(price),reason=reason,
                            entry_fee=entry_fee,exit_fee=exit_fee,borrow_cost=borrow,
                            net_return=cash/starting-1.))
        qty=0.

    for i in range(len(t)):
        if cash<=0 and qty==0:
            break
        # At open, an existing position has accrued one interval since the
        # previous open; charge one minute at the prior observed close.
        if qty<0:
            cost=abs(qty)*last_close*settings.short_borrow_apr/(365*24*60)
            cash-=cost; borrow+=cost
        if qty==0 and sig[i] in (-1,1) and (sig[i]>0 or settings.allow_short):
            if np.isfinite(initial[i]) and initial[i]>0:
                starting=cash
                direction=int(sig[i]); entry=float(o[i])
                entry_time=decision[i]
                qty=direction*cash/(entry*(1+fee))
                entry_fee=abs(qty)*entry*fee; borrow=0.
                cash-=qty*entry+entry_fee
                stop=entry-direction*initial[i]; peak=entry
        # If both gap/stop and maintenance trigger at open, execute at open.
        if qty!=0:
            direction=int(np.sign(qty))
            if direction>0 and l[i]<=stop:
                price=min(o[i],stop)
                close_trade(i,price,"STOP",decision[i] if o[i]<=stop else t[i])
            elif direction<0:
                margin_price=cash/(abs(qty)*(1+settings.maintenance))
                trigger=min(stop,margin_price)
                if h[i]>=trigger:
                    price=max(o[i],trigger)
                    reason="MARGIN" if margin_price<=stop else "STOP"
                    if o[i]>=margin_price:
                        reason="MARGIN"
                    close_trade(i,price,reason,decision[i] if o[i]>=trigger else t[i])
        if qty!=0:
            if i==len(t)-1:
                if qty<0:
                    cost=abs(qty)*c[i]*settings.short_borrow_apr/(365*24*60)
                    cash-=cost; borrow+=cost
                close_trade(i,c[i],"SESSION_END",t[i])
            else:
                if qty>0:
                    peak=max(peak,h[i])
                    if np.isfinite(trail[i]) and trail[i]>0:
                        stop=max(stop,peak-trail[i])
                else:
                    peak=min(peak,l[i])
                    if np.isfinite(trail[i]) and trail[i]>0:
                        stop=min(stop,peak+trail[i])
        last_close=c[i]
    if qty!=0:
        raise RuntimeError("Unclosed position.")
    return cash-1.,records


def sleeve_returns(minute,signals,initial_dist,trailing_dist,session_bounds,settings):
    """Run a fresh unit-capital sleeve on each complete session, label UTC day.

    Missing sessions are recorded in the supplied schedule, not filled with
    synthetic OHLC. The caller chooses how to handle excluded sessions.
    """
    values=[]; records=[]
    for day,first,last in session_bounds:
        if first is None:
            values.append((day,0.)); continue
        a=minute.index.searchsorted(first); b=minute.index.searchsorted(last,side="right")
        segment=minute.iloc[a:b]
        # Faster skip if no nonzero observation could open a trade.
        s=signals.loc[first-pd.Timedelta("1min"):last-pd.Timedelta("1min")]
        if not len(s) or not (s!=0).any():
            values.append((day,0.)); continue
        ret,events=session_trades(segment,s,initial_dist,trailing_dist,settings=settings)
        values.append((day,ret))
        records.extend(events)
    return pd.Series(dict(values),dtype=float),pd.DataFrame(records)
