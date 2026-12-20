# BTC Hawkes volatility research checkpoint — 20 December 2026

**Status: research branch closed.** The Hawkes-inspired indicator predicts volatility, but did not improve on a conventional volatility forecast or the original Donchian trading strategy in the tested configurations. Do not repeat these experiments or tune thresholds to rescue them. This is a compact context handoff, not a publication or a recommendation to trade. Read alongside Donchian_research_checkpoint.md before revisiting either strategy. Keep the general engine independent of the strategy; run studies on the user's WSL PC.

## 1. Standalone volatility prediction

Hypothesis: recent large candle ranges predict larger future price movements, not their direction.

Use the original BTCUSDT training partition (3,894,493 minute observations, 2017-08-17 04:01 to 2025-02-01 15:12 UTC; exclusive cutoff 2025-02-01 15:12:12). Reserved test partition not opened in this branch.

- Fixed time candles: 1min, 5min, 15min, 1h, 4h, 12h, 1d.
- ATR reference durations: 7, 14, 28, 56 calendar days.
- Exponential half-lives: 15min, 1h, 4h, 12h, 1d, 3d, 7d; exclude half-lives shorter than a candle. 156 configurations.
- True range = max(log(high/low), abs(log(high/previous close)), abs(log(low/previous close))). ATR = mean previous true ranges over the chosen duration, excluding current bar. R = log(high/low) / ATR. H = normalized exponentially weighted mean of R, weight for age a = 2^(-a/half-life). This is a Hawkes-inspired range filter, NOT an estimated Hawkes point-process intensity. Completed candles only; 95% ATR coverage and five-half-life warm-up.
- Reuse CUSUM events (daily volatility EWMA span 100; threshold 1). Target = future RMS five-minute log returns / preceding 14-day RMS five-minute log returns, with intervals anchored to each event. Future windows 1h, 4h, 1d, 7d. 4,399 CUSUM events; 2,411 complete common observations across all tests.
- Test positive linear association of H with target, and whether H adds positive information after controlling for unsmoothed R. Use the existing generalized centered influence calendar-block maximum-statistic bootstrap (112-day circular blocks, 4,999 draws, seed 42, adjusted p < 0.05). 624 marginal H + 112 raw R + 624 conditional H comparisons = 1,360. Both marginal and conditional H tests must pass.
- Results: family p = 0.0002; 418/624 marginal H configurations significant; 334/624 pass both tests. Evidence of volatility predictive association beyond raw normalized range in development, not price-direction prediction or trading edge.

## 2. Plateaus and comparison with conventional EWMA

Plateau = fully passing rectangle of at least three consecutive ATR values and three consecutive half-lives, separately for candle size and future window. Keep all maximal rectangles and select existing tested values nearest arithmetic midpoint (ties prefer larger). 24 rectangles: 8 for 1h, 10 for 4h, 6 for 1d, none for 7d. 16 unique midpoint configurations. No qualifying plateaus for 12h/1d candles.

Within each future window, group midpoint forecasts by complete-link absolute Pearson correlation >= 0.8; retain cluster medoid. Full-training representatives: 15min candles / ATR 14d / half-life 12h for 1h future volatility; 15min / ATR 28d / half-life 12h for 4h and 1d. No 7d representative. Two distinct representatives in total.

For fair forecast comparison, redo selection in each preceding training period (six chronological six-month evaluation folds, four years initial history). Standardize retained H forecasts on fitting data and average equally; use nonnegative-slope linear calibration to predict relative volatility. Conventional benchmark: EWMA RMS five-minute returns / same previous 14-day RMS, select from the same seven half-lives by fitting MSE, use same calibration. When no Hawkes plateau qualifies, fall back to EWMA, retaining observations. Pair squared prediction errors on identical events (1,506 per horizon); jointly adjusted one-sided block test of Hawkes error reduction.

| Future window | Hawkes MSE | EWMA MSE | Adjusted p for improvement |
|---|---:|---:|---:|
| 1h | 2.029325 | 1.693122 | 1.0000 |
| 4h | 0.885753 | 0.778955 | 1.0000 |
| 1d | 0.359934 | 0.342380 | 0.9972 |
| 7d | 0.197234 | 0.191692 | 1.0000 |

No demonstrated improvement over EWMA. Hawkes has higher observed MSE in every horizon. This does not prove a significant deterioration.

## 3. Donchian + volatility experiments

Both trading variants used the same two volatility settings (15min time candles, 12h half-life, 14d and 28d reference durations) and equal average of the two ratios, fixed threshold 1. No threshold or volatility-weight optimization. Hawkes ratio H above; matched EWMA comparator = sqrt(EWMA squared 15min log returns / previous rolling mean squared log returns). This trading comparator differs from the calibrated standalone EWMA forecast.

- Entry filter: require volatility ratio > 1 at actual Donchian breakout. Otherwise stay neutral until another qualified breakout. An opposite breakout ends existing position, whether or not new direction qualifies. Falling volatility alone does not exit.
- Early exit: ordinary Donchian entries; if the ratio crosses from > 1 to <= 1 on consecutive known completed 15min bars, set forecast to zero. A new raw breakout can reopen, even at low volatility. Exit wins a simultaneous breakout. No automatic reentry via persistent direction; no crossing inferred over missing data. Clock-aware exits may occur between Donchian candles.

All three strategies in each comparison used the combined original + larger Donchian candle family (1min, 5min, 15min, 1h, 4h, 12h, 24h, 48h, 72h, 168h), same 76-lookback grid, same frozen full development/selection/weight-validation methodology. Long/cash, unlevered, 0.105% cost per side, 5 percentage-point trade threshold; six folds on 2021-08-18 through 2024-08-18 (1,096 days). Compare final applied weight-policy curves, not best fitted weights. Baseline is the COMBINED candle family's 0.87651, not small-only 0.9149.

| Strategy | Net Sharpe | Difference vs Donchian | Nominal p | Adjusted p |
|---|---:|---:|---:|---:|
| Donchian (combined candles) | 0.876510 | — | — | — |
| Donchian + EWMA entry | 0.820796 | -0.055713 | 0.5756 | 1.0 |
| Donchian + Hawkes entry | 0.498202 | -0.378308 | 0.8770 | 1.0 |
| Donchian + EWMA exit | 0.670826 | -0.205683 | 0.6382 | 1.0 |
| Donchian + Hawkes exit | 0.530096 | -0.346414 | 0.7702 | 1.0 |
| Buy and hold | 0.450325 | — | — | — |

Each planned pair of improvements vs original uses existing paired one-sided Sharpe block-bootstrap test plus Holm correction over the two variants. No improvements passed. For entry filters, always-trained weights also underperformed equal weights (Hawkes 0.4591 vs 0.5066; EWMA 0.7004 vs 0.8208). Hawkes applied policy 0.4982 is not its always-equal score.

Early exits appeared to protect more capital in 2022 but captured substantially less of 2023–24 rally. Possible explanation: volatility predicts movement magnitude, not direction or trend persistence; calm trends may persist. Trade-level attribution was NOT conducted. No fresh holdout tested for these variants. Fixed trading volatility settings were discovered on the full development sample, so trading comparisons are exploratory, not independent validation of discovery. Corrections within each experiment do not control for the entire accumulated strategy search.

## 4. Reproduction and evidence

WSL project ~/projects/financial_research_engine (GitHub aRvi0nE/financial-research-engine).
Run from root with activated environment:
- python run_hawkes_study.py (standalone study; --plateau-only reuses completed tests)
- python run_hawkes_validation.py (correlation and EWMA comparison)
- python run_donchian_volatility.py (entry)
- python run_donchian_volatility_exit.py (exit)

Relevant documentation: HAWKES_VOLATILITY_README.md, HAWKES_VALIDATION_README.md, DONCHIAN_VOLATILITY_README.md, DONCHIAN_VOLATILITY_EXIT_README.md. Causal auxiliary inputs belong in strategy definitions; generalized association, plateau, validation and trading engine remain strategy-independent. No need to rerun to recover conclusions.

Evidence supplied by local runs: summary(20261220-004851).json, plateaus.csv, correlation_groups.csv, forecast_comparison.csv, comparison.csv (entry), comparison(1).csv (exit), equity plots and entry summaries dated 2026-12-20. Values transcribed from outputs, not independently recomputed. Keep raw results locally; commit checkpoint and source files, not prices/caches/Zone.Identifier files.

**Next:** investigate a genuinely different predictive hypothesis. Do not select or deploy a trading strategy merely because its development Sharpe is positive. Original Donchian failed to establish robust holdout superiority (see prior checkpoint).
