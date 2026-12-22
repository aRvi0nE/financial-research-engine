"""Upstream pair-universe research, not a directional strategy/backtest.

Uses the engine's development panel, runtime, and outer fold schedule. No
strategy selection or execution gates are bypassed: this only proposes pairs.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd

from research.general.config import ResearchProtocol
from research.general.panel_data import bar_minutes
from research.general.pipeline import schedule
from research.general.runtime import ordered_map, current
from research.general.resource_arrays import panel_digest


@dataclass(frozen=True)
class PairScreenSpec:
    frequency: str
    min_correlation: float
    min_history_days: int
    adf_lags: int
    alpha: float
    discovery_fraction: float
    embargo_days: int

    def __post_init__(self):
        bar_minutes(self.frequency)
        if not (0 <= self.min_correlation < 1 and 0 < self.alpha < 1 and
                0 < self.discovery_fraction < 1 and self.min_history_days >= 1 and
                self.adf_lags >= 0 and self.embargo_days >= 1):
            raise ValueError("Invalid pair-screen configuration")
        if self.min_bars < 2 * self.adf_lags + 10:
            raise ValueError("Minimum history cannot accommodate declared ADF lags")

    @property
    def min_bars(self):
        return self.min_history_days * (1440 // bar_minutes(self.frequency))


def holm(pvalues, family_size=None):
    """Holm adjustment, including omitted hypotheses conservatively as p=1."""
    p = np.asarray(pvalues, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-values")
    m = len(p) if family_size is None else family_size
    if m < len(p):
        raise ValueError("Family cannot be smaller than its tested subset")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(len(p))) * p[order]))
    return adjusted


def longest_joint_run(prices):
    """Longest complete contiguous joint segment; ties prefer the more recent.

    Selection depends on data availability, not price changes or p-values.
    Caller supplies a dense, regular clock with absent candles kept as NaN.
    """
    valid = np.isfinite(prices).all(axis=1)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if not len(boundaries):
        return slice(0, 0)
    starts, ends = boundaries[::2], boundaries[1::2]
    k = len(starts) - 1 - int(np.argmax((ends-starts)[::-1]))
    return slice(int(starts[k]), int(ends[k]))


def aggregate_prices(data, native_frequency, frequency):
    n, rem = divmod(bar_minutes(frequency), bar_minutes(native_frequency))
    if n < 1 or rem:
        raise ValueError("Pair-screen frequency must be a multiple of panel frequency")
    if not data.index.is_monotonic_increasing or data.index.has_duplicates or data.index.tz is None:
        raise ValueError("Expected sorted unique UTC panel")
    if not np.all(np.diff(data.index.as_unit("ns").asi8) == pd.Timedelta(native_frequency).value):
        raise ValueError("Expected dense native clock, with absent candles as NaN")
    px = data["close"].where(data["close"] > 0)
    if n > 1:
        g = px.resample(frequency, closed="right", label="right")
        px = g.last().where(g.count() == n).loc[:data.index[-1]]
    return np.log(px)


def correlation_tables(log_prices, min_bars):
    """Correlate one-step log returns, never returns bridged across gaps."""
    returns = log_prices.diff()
    valid = returns.notna().astype(np.int32)
    count = valid.T @ valid
    correlation = returns.corr(min_periods=min_bars)
    return correlation, count


def _test_pair(job):
    from statsmodels.tsa.stattools import coint, adfuller
    from statsmodels.tools.sm_exceptions import CollinearityWarning
    pair, values, index, spec, orientation, prior = job
    a, b = pair
    run = longest_joint_run(values)
    v = values[run]
    row = dict(asset_a=a, asset_b=b, observations=len(v),
               segment_start=str(index[run.start]) if len(v) else None,
               segment_end=str(index[run.stop-1]) if len(v) else None,
               status="INSUFFICIENT_CONTIGUOUS_HISTORY", p_raw=np.nan,
               p_pair=np.nan, beta=np.nan, intercept=np.nan,
               orientation=orientation, p_a_on_b=np.nan, p_b_on_a=np.nan, adf_a_level=np.nan, adf_b_level=np.nan,
               adf_a_difference=np.nan, adf_b_difference=np.nan, i1_compatible=False,
               frozen_spread_adf_p=np.nan, half_life_bars=np.nan)
    if len(v) < spec.min_bars:
        return row
    def adf(x):
        return float(adfuller(x, maxlag=spec.adf_lags, regression="c", autolag=None)[1])
    try:
        choices = range(2) if orientation is None else (orientation,)
        results = []
        for k in choices:
            y, x = v[:, k], v[:, 1-k]
            with warnings.catch_warnings():
                warnings.simplefilter("error", CollinearityWarning)
                stat, p, _ = coint(y, x, trend="c", maxlag=spec.adf_lags, autolag=None)
            if not np.isfinite(stat) or not np.isfinite(p):
                raise ValueError("Degenerate cointegration test")
            intercept, beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
            results.append((float(p), int(k), float(intercept), float(beta), float(stat)))
        for result in results:
            row["p_a_on_b" if result[1] == 0 else "p_b_on_a"] = result[0]
        p, k, intercept, beta, stat = min(results, key=lambda x: (x[0], x[1]))
        row.update(p_raw=p, p_pair=min(1., p*len(results)), beta=beta, intercept=intercept,
                   orientation=k, dependent=pair[k], hedge=pair[1-k], coint_stat=stat)
        # Engle-Granger assumes I(1); these ADF diagnostics are conservative
        # compatibility gates, not a proof of integration order.
        al, bl = adf(v[:, 0]), adf(v[:, 1])
        ad, bd = adf(np.diff(v[:, 0])), adf(np.diff(v[:, 1]))
        compatible = al >= spec.alpha and bl >= spec.alpha and ad < spec.alpha and bd < spec.alpha
        spread = v[:, k] - intercept - beta*v[:, 1-k]
        # AR(1) half-life is descriptive, not a selection parameter.
        phi = float(np.linalg.lstsq(np.column_stack([np.ones(len(spread)-1), spread[:-1]]), spread[1:], rcond=None)[0][1])
        row.update(adf_a_level=al, adf_b_level=bl, adf_a_difference=ad, adf_b_difference=bd,
                   i1_compatible=compatible, half_life_bars=float(-np.log(2)/np.log(phi)) if 0 < phi < 1 else np.nan,
                   status="TESTED")
        if prior is not None:
            frozen = v[:, k]-prior[0]-prior[1]*v[:, 1-k]
            # Diagnostic of the discovery hedge on fresh data; not a new EG p-value.
            row["frozen_spread_adf_p"] = adf(frozen)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, CollinearityWarning) as exc:
        row.update(status="NONTESTABLE", reason=str(exc), p_raw=np.nan, p_pair=np.nan)
    return row


def _test_candidates(prices, plans, spec, family_size, stage):
    rows = []
    jobs = ((pair, prices.loc[:, list(pair)].to_numpy(), prices.index, spec, orientation, prior)
            for pair, orientation, prior in plans)
    for i, row in enumerate(ordered_map(_test_pair, jobs, parallel=len(plans) > 1), 1):
        rows.append(row)
        if i % 50 == 0 or i == len(plans):
            print(f"    {stage}: {i:,}/{len(plans):,} pairs", flush=True)
    if not rows:
        return pd.DataFrame({"asset_a":pd.Series(dtype=str), "asset_b":pd.Series(dtype=str),
                             "p_raw":pd.Series(dtype=float), "p_pair":pd.Series(dtype=float),
                             "p_adjusted":pd.Series(dtype=float), "passed":pd.Series(dtype=bool),
                             "status":pd.Series(dtype=str)})
    t = pd.DataFrame(rows)
    t["p_adjusted"] = holm(t.p_pair.fillna(1).to_numpy(), family_size=family_size)
    t["passed"] = ((t.status == "TESTED") & t.i1_compatible & (t.beta > 0) & (t.p_adjusted < spec.alpha))
    t["family_size"] = family_size
    return t


def _write_matrix(corr, count, folder):
    corr.to_csv(folder / "return_correlation.csv")
    count.to_csv(folder / "return_overlap_counts.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    size = min(32, max(8, len(corr)*0.25))
    fig, ax = plt.subplots(figsize=(size, size))
    cmap = plt.get_cmap("RdBu").copy(); cmap.set_bad("#dddddd")
    if len(corr) == 0:
        ax.text(.5,.5,"No eligible instruments",ha="center",va="center",transform=ax.transAxes)
        ax.set_axis_off(); fig.savefig(folder/"return_correlation.png", dpi=140); plt.close(fig)
        return
    img = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    fontsize = max(4, min(9, 500/max(1, len(corr))))
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=fontsize)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=fontsize)
    ax.set_title("Discovery: Pearson correlation of synchronized log returns")
    fig.colorbar(img, ax=ax, fraction=.035, pad=.02)
    fig.tight_layout(); fig.savefig(folder/"return_correlation.png", dpi=140); plt.close(fig)


def scan_fold(log_prices, panel, screen, delistings, fit_end, discovery_cut, spec, folder):
    folder.mkdir(parents=True, exist_ok=True)
    discovery = log_prices.loc[log_prices.index < discovery_cut]
    confirmation_start = discovery_cut + pd.Timedelta(days=spec.embargo_days)
    confirmation = log_prices.loc[(log_prices.index >= confirmation_start) & (log_prices.index <= fit_end)]
    if len(discovery) == 0 or len(confirmation) == 0:
        raise ValueError("Insufficient disjoint discovery and confirmation dates")
    membership = screen.membership(panel.loc[panel.index < discovery_cut])
    roster = sorted((set(membership.columns[membership.any(axis=0)]) | {screen.benchmark}) & set(log_prices.columns))
    # Already-public notices are known at selection time; no future removals.
    unavailable = {d.symbol for d in delistings if d.notice < discovery_cut}
    roster = [s for s in roster if s not in unavailable]
    discovery = discovery.loc[:, roster]
    confirmation = confirmation.loc[:, roster]
    corr, count = correlation_tables(discovery, spec.min_bars)
    _write_matrix(corr, count, folder)
    pairs = list(combinations(roster, 2))
    candidates = [(a, b) for a, b in pairs if pd.notna(corr.loc[a, b]) and corr.loc[a, b] >= spec.min_correlation]
    set_candidates = set(candidates)
    table = pd.DataFrame([dict(asset_a=a, asset_b=b, correlation=corr.loc[a,b], observations=int(count.loc[a,b]),
                              above_threshold=(a,b) in set_candidates) for a,b in pairs],
                         columns=["asset_a", "asset_b", "correlation", "observations", "above_threshold"])
    table.to_csv(folder/"pair_correlation.csv", index=False)
    print(f"  {len(roster)} assets | {len(pairs):,} possible pairs | {len(candidates):,} above correlation threshold", flush=True)
    d = _test_candidates(discovery, [(p, None, None) for p in candidates], spec, len(pairs), "discovery")
    d = d.merge(table[["asset_a", "asset_b", "correlation"]], on=["asset_a", "asset_b"], how="left")
    d.to_csv(folder/"discovery_cointegration.csv", index=False)
    frozen = d.loc[d.passed.astype(bool)]
    plans = [((r.asset_a,r.asset_b), int(r.orientation), (r.intercept,r.beta)) for r in frozen.itertuples()]
    frozen.to_csv(folder/"frozen_confirmation_pairs.csv", index=False)
    print(f"  {len(plans)} discovery passes; frozen for confirmation", flush=True)
    c = _test_candidates(confirmation, plans, spec, len(plans), "confirmation")
    cc, _ = correlation_tables(confirmation, spec.min_bars)
    c["confirmation_correlation"] = [cc.loc[a,b] for a,b in zip(c.asset_a,c.asset_b)]
    c = c.merge(frozen[["asset_a", "asset_b", "p_adjusted", "correlation"]], on=["asset_a","asset_b"], how="left", suffixes=("", "_discovery"))
    c.to_csv(folder/"confirmation_cointegration.csv", index=False)
    survived = c.loc[c.passed.astype(bool)]
    survived.to_csv(folder/"confirmed_pairs.csv", index=False)
    result = dict(fit_end=str(fit_end), discovery_exclusive_end=str(discovery_cut), confirmation_start=str(confirmation_start),
                  roster=roster, possible_pairs=len(pairs), correlation_passes=len(candidates),
                  discovery_tested=int((d.status=="TESTED").sum()),
                  discovery_raw_significant=int((d.p_raw < spec.alpha).sum()),
                  discovery_adjusted_significant=int((d.p_adjusted < spec.alpha).sum()), discovery_passes=len(frozen),
                  confirmation_tested=int((c.status=="TESTED").sum()),
                  confirmation_raw_significant=int((c.p_raw < spec.alpha).sum()),
                  confirmation_adjusted_significant=int((c.p_adjusted < spec.alpha).sum()), confirmation_passes=len(survived),
                  confirmed_pairs=[list(x) for x in zip(survived.asset_a,survived.asset_b)])
    (folder/"summary.json").write_text(json.dumps(result, indent=2))
    return result


def run_pair_discovery(*, data, loader, cutoff, spec, output_dir):
    import statsmodels
    boundary = pd.Timestamp(cutoff)
    if boundary.tz is None:
        raise ValueError("Explicit UTC cutoff required")
    boundary = boundary.tz_convert("UTC")
    panel = loader.load(data, boundary)
    if not len(panel) or panel.index[-1] >= boundary:
        raise ValueError("Holdout exposure or empty development panel")
    if loader.screen is None:
        raise ValueError("Historical liquidity screen required")
    out = Path(output_dir)/("pair_screen_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True)
    protocol = ResearchProtocol(horizons=("1d",))  # schedule only; no directional research
    folds = schedule(panel.index, protocol)
    if not folds:
        raise ValueError("No complete outer development folds")
    log_prices = aggregate_prices(panel, loader.frequency, spec.frequency)
    print("Hashing development panel for pair-screen provenance", flush=True)
    manifest = dict(spec=asdict(spec), exclusive_cutoff=str(boundary), holdout_evaluated=False,
                    data_hash=panel_digest(panel), development_start=str(panel.index[0]), development_end=str(panel.index[-1]),
                    screen=asdict(loader.screen), delistings=[asdict(x) for x in loader.delistings],
                    statsmodels=statsmodels.__version__, pandas=pd.__version__, numpy=np.__version__,
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    workers=current().workers if current() else 1, method="exploratory upstream pair discovery; no trading")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    results=[]
    for i,(fit_end,eval_end,a,b) in enumerate(folds,1):
        discovery_cut=(panel.index[0]+(fit_end-panel.index[0])*spec.discovery_fraction).normalize()
        print(f"Fold {i}/{len(folds)}: training through {fit_end} | discovery before {discovery_cut}",flush=True)
        res=scan_fold(log_prices.loc[:fit_end],panel.iloc[:a],loader.screen,loader.delistings,
                      fit_end,discovery_cut,spec,out/f"fold_{i:02d}")
        results.append(dict(fold=i, **res))
        if current(): current().release_processes()
        (out/"summary.json").write_text(json.dumps(dict(status="IN_PROGRESS", holdout_evaluated=False, folds=results),indent=2))
    counts={}
    for r in results:
        for pair in r["confirmed_pairs"]: counts.setdefault(tuple(pair),[]).append(r["fold"])
    stability=pd.DataFrame([dict(asset_a=a,asset_b=b,folds_confirmed=len(v),fold_numbers=",".join(map(str,v)))
                            for (a,b),v in sorted(counts.items(),key=lambda x:(-len(x[1]),x[0]))],
                           columns=["asset_a","asset_b","folds_confirmed","fold_numbers"])
    stability.to_csv(out/"pair_stability.csv",index=False)
    summary=dict(status="COMPLETE",holdout_evaluated=False,folds=results,unique_confirmed_pairs=len(counts),
                 confirmed_in_all_folds=sum(len(v)==len(results) for v in counts.values()))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(f"Results: {out}",flush=True)
    return out
