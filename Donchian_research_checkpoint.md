# BTC Donchian research checkpoint — 19 December 2026

Purpose: compact context for future sessions; not a publication or recommendation to trade. Read before discussing this strategy again. Do not reconstruct the entire chat or repeat completed experiments.

## Status / next step

Plain Donchian study closed for now. Original small-candle, non-decaying, long/cash pipeline with equal weights is the reference configuration (based on development evidence, NOT selecting a holdout winner). It did not demonstrate robust superiority to buy-and-hold on the test period. Stop tuning this strategy based on these results. Next idea: distinct Donchian + Hawkes-process volatility/activity filter (filter low-activity breakouts or exit when activity subsides). Define hypothesis and rules first; use the existing general engine and methodology.

Goal: build a general strategy-research engine and find a strategy that improves on BTC buy-and-hold while controlling drawdowns. User prefers first-principles, plain explanations, defined symbols, consistent terminology and small steps; provide local WSL code, do not run substantive simulations yourself unless asked. Strategy-specific settings belong in strategy files, not engine code.

## Dataset and baseline

- Binance BTCUSDT minute history, August 2017 to 2026-12-15. Actual original split cutoff in frozen research: 2025-02-01 15:12:12 UTC (~80/20 chronological). Earlier exploratory runs used slightly different boundaries; do not mix their scores.
- Full development walk-forward: 2021-08-18 to 2024-08-18 (1,096 UTC daily returns; 6 complete six-month folds; first four years for initial fit, 167-day final partial development fold omitted).
- Holdout walk-forward: 2025-02-02 to 2026-12-15 (681 days, 4 periods including final partial period); first fit original training only, later fits use earlier observations only.
- Close-only Donchian: close strictly above max of previous lookback interval sets +1; below previous min sets -1; otherwise retain prior forecast. Lookback is elapsed clock time, not number of candles. Completed bars only, strictly earlier bar for execution.
- Long/cash maps +1 to long and -1 to cash; continuous target is weighted average of each positive forecast, not an all-in binary trade. Long/short uses signed weighted average. Zero risk-free rate; daily net Sharpe = mean daily return / sample SD × sqrt(365). Commission + assumed half-spread = 0.105% of traded notional per side, 5-percentage-point position deviation threshold. Accounts start at 1; holdings carry across fold boundaries, close at end. Short/leveraged model uses hypothetical 6% APR and 10% maintenance margin, not actual historical funding/liquidation rules.

## Frozen general methodology (current implementation, not earlier abandoned classifier)

1. Rank time, tick, volume and dollar bars separately at each strategy-declared nominal frequency, using weekly bar-count CV, mean absolute return autocorrelation lags 1–10, variation in monthly return variance, and Jarque–Bera/N (all lower better). Pareto ranking; no profitability in sampling choice. Activity bars approximate from minute candles (not actual ticks); adaptive thresholds from past activity (20% initial calibration, 30-day adaptive window). Nominal frequencies do not mean fixed durations for activity bars.
2. CUSUM event filter on minute prices; past daily-return volatility (EWMA span 100; daily return horizon one day, span is not horizon), threshold multiplier 1. At common CUSUM event timestamps evaluate candidate forecasts and future returns over 1, 7, 30, 90 calendar days. Original triple-barrier/24h labels, sequential bootstrap, purged classifier, SFI/MDA were tried but NOT part of the final test. Classifier log loss 0.813 vs 0.692 baseline; no reason to force ML here.
3. Predictive-power test: bullish-minus-bearish mean future return (for continuous forecasts, twice regression slope of return on forecast). This is predictive association, not trading Sharpe. Account for overlap and parameter search using centered daily influence contributions, circular consecutive-day block bootstrap (180 calendar days = 2 × longest tested horizon, 4,999 draws, seed 42); divide observed effect and bootstrap effects by bootstrap SE; compare against maximum standardized null statistic over all planned comparisons. Positive effect and adjusted p < 0.05. Chosen research procedure, not prescribed verbatim by López de Prado.
4. Strategy declares grid: 76 log-refined lookbacks from 12h to 8,760h; require lookback >= 3 nominal bar periods. Within each representation and return horizon require >=3 consecutive significant lookbacks; select tested point nearest arithmetic midpoint of first/last coordinates (tie: longer). Deduplicate by absolute forecast correlation >=0.80, complete-link groups; representative highest average absolute within-group correlation (deterministic tie). No qualifying signals => cash.
5. For each six-month future evaluation, rerun sampling, events, predictive screening, plateau and redundancy selection using only its past. Fit weights on past selected forecasts: nonnegative sum-to-one grid (1% increments for <=3 signals; coarser if needed to cap 5,151 candidates); optimize net Sharpe over rolling 234-calendar-day windows with one-day step, average winners/ties. Not a literal reproduction of Carver's bootstrap. Equal weights when <2 signals or insufficient history.
6. Weight validation (latest update): PBO diagnostic for fixed candidate weight grid, 16 contiguous chronological blocks; all 12,870 8/8 splits. Select max Sharpe on first half and rank on complementary half; fraction at/below median, averaged ties. PBO is NOT probability the entire strategy or averaged weights will fail. Continuous paired equal vs trained net daily return comparison, using only earlier completed evaluation periods, with one-sided studentized circular-block bootstrap Sharpe difference, 4,999 draws, seed 42, data-driven block length from influence/autocovariance, >=8 effective blocks. Choose trained only if gap positive, p<0.05 and lower one-sided 95% bound >0; otherwise equal. PBO does not gate. Holdout policy fixed from complete development comparison; forecast selection and numeric weight fits may update chronologically.
7. Do not select variants or tune based on holdout performance. Same BTC holdout has already been viewed repeatedly; report honestly as retrospective evidence, not fresh independent confirmation. Nominal repeated tests are not a joint guarantee, and lack of significance is not proof of no edge.

## Main results (net, same dates, no leverage unless indicated)

| Configuration | Dev Sharpe | Holdout Sharpe | Holdout cumulative return |
|---|---:|---:|---:|
| Buy and hold | 0.4503 | -0.6944 | -54.63% |
| Original candles (1min,5min,15min,1h,4h), equal long/cash | 0.9149 | -1.0811 | -42.88% |
| Combined original + larger, equal long/cash | 0.8765 | -1.2327 | -48.47% |
| Larger only (12h,24h,48h,72h,168h), equal long/cash | 0.6248 | -0.9012 | -42.76% |
| Original long/short | 0.8603 | -0.7113 | -44.36% |
| Decaying original long/cash | 0.1385 | not run | — |
| Decaying original long/short | 0.3945 | not run | — |
| Original long/cash, fixed 1.71x volatility-matched targets | 0.878 (calibration) | -1.099 | ~-65% (plot) |

Decay: full strength for h days after actual breakout (same-direction breakout resets age); linear decline to zero over next h days. h=1,7,30,90 paired to same return horizon, original reference and decayed forecast both must pass. Failed development; not selected. Larger candle hypothesis (reduce whipsaws/noise) did not improve development; tested both holdouts for descriptive comparison, not winner selection. Leverage worsened test performance; development-matched volatility does not guarantee test-matched risk.

Weight optimization results:
- Earlier fixed selected signals: 4h/84h, 5min/180h, 4h/5280h, volume bars; averaged weights 25.098%,30.6035%,44.2985%. Fixed-grid PBO 82.87%; later weight-only walk-forward Sharpe trained 0.907 vs equal 0.953 (not full-pipeline validation).
- Combined candles: equal 0.8765, trained 0.9030, gap +0.02644, 13-day bootstrap blocks, p=0.2012, lower bound -0.02473. Fold 2–5 PBO 87.09%,65.57%,62.94%,50.27%. Applied equal in all folds; holdout trained -1.1928 (not selected).
- Large only: equal 0.6248, trained 0.3920, gap -0.23276, 4-day blocks, p=0.9804. Fold 3–6 PBO 31.76%,30.07%,39.74%,34.67%. Applied equal throughout; holdout trained -0.8674 (not selected). Low PBO does not establish averaged weights beat equal.
- Original candle reference fold signals vary over time, including no qualifying first fold. Do NOT confuse the earlier fixed triplet above with the full adaptive pipeline.

Interpretation: historical strategy reduced terminal losses during BTC drawdown but all tested holdout Sharpes were below buy/hold; both lost money. User's suspected whipsaw losses in ranging periods are plausible, not verified by a regime attribution test. Earlier studies on PAXG, WTI, cocoa and natural gas did not establish robust transferable edge with this rule; earlier return-permutation tests are exploratory. Do not assume BTC predicts other assets or all trend-following is invalid.

## Code / source breadcrumbs

WSL project ~/projects/financial_research_engine (GitHub aRvi0nE/financial-research-engine; user runs locally). Activate .venv. Run python run_engine.py --stage development; then --stage holdout. Strategy frequencies in strategies/definitions.py, set DONCHIAN_FREQUENCIES = ORIGINAL_FREQUENCIES (last experiment may have left LARGE or combined setting; restore reference explicitly before baseline runs). StrategySpec declares frequency, allowed parameter combinations, sweeps and forecast callable. Latest archive weight_validation_update.zip updates research/general/weighting.py, weight_validation.py, _general_weight_search.cpp, __init__.py; earlier strategy_sampling_interface.zip. Forecast caches reused; fit caches versioned. No engine rewrite required for a new strategy that fits interface.

Verified saved summaries: full_walk_forward_summary.json; holdout_summary.json; summary.json (long/short development); summary(1).json (long/short holdout); summary(2).json & (3).json (decay); summary(8).json (combined development); summary(10).json (large development); summary(20261219-230242).json (large holdout); summary(20261219-231835).json (combined holdout); pbo_summary.json; walk_forward_summary.json. Earlier report Donchian_BTC_Research_Report.pdf predates latest candle/weight experiments. Results transcribed from summaries/posted charts; not recomputed. Read exact code for implementation changes; checkpoint is not a full statistical audit.
