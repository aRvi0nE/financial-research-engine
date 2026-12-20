# Inverse Donchian — exploratory NQ development screen

Requires the preceding market_days_update installed. Extract this archive
over the project root (replace existing files). From the active project
virtual environment run:

    python -m unittest discover -s tests -p 'test_inverse_donchian.py'
    python run_nasdaq_market_days.py --inverse

The original runner without --inverse still performs the original
one-sided forward Donchian test. No changes to the protocol constants,
sampling, market clock, CUSUM, lookbacks, horizons or eligibility.

The inverse forecast is exactly minus the original persistent close-only
Donchian forecast, including unchanged warm-up and state transitions.
The bootstrap uses the same centered daily scores and same block draws.
The only inference change is the two-sided joint maximum of absolute
standardized statistics across all eligible configurations and horizons.
This adjusts for considering the original and inverse directions together
within this grid. The signed conditional return differences remain signed.
Significant opposite-direction effects cannot enter inverse plateaus.
The original minimum-three-consecutive-significant-grid-point rule,
midpoint selection and absolute correlation clustering are unchanged.

Prior NQ run (unchanged input expected):
- Development rows: 4,415,357
- Market-day equivalents: 1,380 observed native rows per day
- CUSUM events: 4,679; common initialized events: 4,010
- Planned and tested comparisons: 1,516
- Selected sampling: 1min time, 5min volume, 15min time,
  1h time, 4h volume
- Exclusive holdout cutoff: 2023-07-28T06:50:24Z

If these counts or selected methods differ, investigate before comparing.
The inverse bullish/bearish means and counts should be swapped relative
to the original results, and effect_pct should have the opposite sign.
The new summary reports significant (inverse orientation),
significant_opposite (original orientation), and significant_either_direction.
Family p is global across both directions; it need not indicate an inverse
pass. Results go into a new inverse_donchian_nq_market_days_* directory.

This is exploratory because the inverse hypothesis was prompted by
previous development results. The joint correction covers direction and
parameter selection within this study, not all previous strategies
investigated. A positive inverse effect is a conditional return difference,
not proof of profitable long or short trades. No holdout, costs, weight
training, backtest or execution changes. No independent confirmation.

Regression verification: 13 synthetic tests passed (10 previous + 3 new),
including exact inversion, unchanged event coverage, conditional mean
swaps, and equivalence to a joint one-sided maxT family explicitly
containing both signs. The actual NQ data are not available in this
workspace; run the command locally for real results.
