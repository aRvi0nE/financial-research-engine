"""Frozen conditional-return test with a circular block-bootstrap max statistic."""
import numpy as np
import pandas as pd


def run_test(
    prices,
    X,
    horizons=(1, 7, 30, 90),
    n_boot=4999,
    random_state=42,
    *,
    return_events=False,
    right_closed_days=False,
    alternative="greater"
):
    # "greater" is the unchanged original directional hypothesis.
    # "two-sided" covers either direction in the same joint maxT family.
    if alternative not in ("greater", "two-sided"):
        raise ValueError("alternative must be 'greater' or 'two-sided'.")
    rng = np.random.default_rng(random_state)

    price_times = pd.DatetimeIndex(
        pd.to_datetime(prices["timestamp"], utc=True)
    ).as_unit("ns")

    close = prices["close"].to_numpy(dtype=float)

    events = pd.DatetimeIndex(
        pd.to_datetime(X.index, utc=True)
    ).as_unit("ns")

    signals = X.to_numpy(dtype=float)

    if not np.isin(signals, [-1, 1]).all():
        raise ValueError("Signals must be +1 or -1.")

    if (
        not price_times.is_monotonic_increasing
        or price_times.has_duplicates
    ):
        raise ValueError("Invalid price timestamps.")

    # Calculate future returns at each CUSUM event.
    starts = price_times.get_indexer(events)

    if np.any(starts < 0):
        raise ValueError("Event timestamps missing from prices.")

    ends = np.column_stack([
        price_times.get_indexer(
            events + pd.Timedelta(days=h)
        )
        for h in horizons
    ])

    # Every configuration and horizon uses
    # the same set of complete observations.
    valid = (ends >= 0).all(axis=1)

    events = events[valid]
    signals = signals[valid]
    starts = starts[valid]
    ends = ends[valid]

    returns = close[ends] / close[starts, None] - 1

    n = len(events)

    if n == 0:
        raise ValueError("No complete observations.")

    # Calculate conditional mean returns.
    bullish = (signals == 1).astype(float)
    bearish = 1 - bullish

    p_bull = bullish.mean(axis=0)
    p_bear = bearish.mean(axis=0)

    if np.any(p_bull == 0) or np.any(p_bear == 0):
        bad = X.columns[(p_bull == 0) | (p_bear == 0)]
        raise ValueError(
            "Cannot compare bullish and bearish returns: these configurations"
            " have only one state on the common events: "
            + ", ".join(f"{r}/{p}" for r, p in bad)
        )

    mu_bull = (
        bullish.T @ returns
    ) / bullish.sum(axis=0)[:, None]

    mu_bear = (
        bearish.T @ returns
    ) / bearish.sum(axis=0)[:, None]

    difference = mu_bull - mu_bear

    # Centered contributions to the estimated
    # difference, used to construct the null.
    scores = (
        bullish[:, :, None]
        * (returns[:, None, :] - mu_bull[None, :, :])
        / p_bull[None, :, None]
        -
        bearish[:, :, None]
        * (returns[:, None, :] - mu_bear[None, :, :])
        / p_bear[None, :, None]
    )

    scores = scores.reshape(n, -1)

    # Aggregate by calendar day to preserve time
    # spacing, including days without CUSUM events.
    day_index = (events - pd.Timedelta(nanoseconds=1)).normalize() if right_closed_days else events.normalize()
    days = (day_index - day_index[0]).days.to_numpy()

    n_days = int(days.max()) + 1

    daily = np.zeros((n_days, scores.shape[1]))

    np.add.at(daily, days, scores)

    daily -= daily.mean(axis=0)

    # Circular block bootstrap.
    block_days = 2 * max(horizons)

    if n_days < 2 * block_days:
        raise ValueError(
            "Insufficient history for block bootstrap."
        )

    doubled = np.concatenate([daily, daily], axis=0)

    prefix = np.vstack([
        np.zeros(daily.shape[1]),
        np.cumsum(doubled, axis=0)
    ])

    lengths = np.full(
        int(np.ceil(n_days / block_days)),
        block_days,
        dtype=int
    )

    lengths[-1] = n_days - block_days * (
        len(lengths) - 1
    )

    boot = np.empty((n_boot, daily.shape[1]))

    for i in range(n_boot):

        locations = rng.integers(
            0, n_days, size=len(lengths)
        )

        block_sums = (
            prefix[locations + lengths]
            - prefix[locations]
        )

        boot[i] = block_sums.sum(axis=0) / n

    # Standardize so that long horizons do not
    # dominate merely because returns are larger.
    se = boot.std(axis=0, ddof=1)

    if np.any(~np.isfinite(se)) or np.any(se <= 0):
        raise ValueError("Degenerate bootstrap variance.")

    observed = difference.ravel() / se

    if alternative == "two-sided":
        observed = np.abs(observed)
        null_max = np.abs(boot / se).max(axis=1)
    else:
        null_max = (boot / se).max(axis=1)

    # P-values adjusted across ALL configurations
    # and prediction horizons.
    adjusted_p = (
        1 + (
            null_max[:, None] >= observed[None, :]
        ).sum(axis=0)
    ) / (n_boot + 1)

    family_p = (
        1 + np.sum(null_max >= observed.max())
    ) / (n_boot + 1)

    results = pd.DataFrame({
        "representation": np.repeat(
            X.columns.get_level_values(0),
            len(horizons)
        ),
        "lookback": np.repeat(
            X.columns.get_level_values(1),
            len(horizons)
        ),
        "return_horizon_days": np.tile(
            horizons, X.shape[1]
        ),
        "bullish_mean_pct": 100 * mu_bull.ravel(),
        "bearish_mean_pct": 100 * mu_bear.ravel(),
        "difference_pct": 100 * difference.ravel(),
        "adjusted_p": adjusted_p
    })

    results = results.sort_values("adjusted_p").reset_index(drop=True)
    results.attrs.update(
        observations=n,
        comparisons=len(results),
        bootstrap_block_days=block_days,
        bootstrap_draws=n_boot,
        random_state=random_state,
        family_p=float(family_p),
        alternative=alternative,
    )
    return (results, events) if return_events else results
