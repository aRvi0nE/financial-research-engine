# How the research engine works

[README](../README.md) · [Exact protocol and implementation history](../ENGINE_V3.md)

The engine asks two different questions:

1. **Can the signal predict future returns?** This is a statistical question.
2. **Can we make money using that signal under a defined trading rule and cost model?** This is a backtesting question.

The first can be true while the second is false. Much of the project's research found exactly that.

The examples below use invented numbers to explain the method. They are not backtest results. The actual experiments are in [research findings](research_findings.md).

## 1. Strategy and configuration

A strategy turns past market data into a forecast. A simple example is a Donchian breakout: compare the current completed price with the highest and lowest prices in a previous window. The window length is a parameter.

A configuration tells the program which strategy to use, which window lengths and candle sizes to test, how to measure future returns, which data to use and how to simulate trades. These are separate from the shared research procedures.

This separation is the reason for the repository's structure. A new strategy should not need a new significance-testing program or a new main backtest script. The main program, [run_engine.py](../run_engine.py), passes the requested strategy and settings to the shared [pipeline](../research/general/pipeline.py). The strategy-specific code lives in `strategies/`; the experiment settings live in `configs/`.

**Start reading:** [demo_synthetic.py](../configs/demo_synthetic.py) is small enough to follow. The function `persistence_forecast` uses the sign of the preceding completed price change and a scale parameter. This is intentionally a trivial signal.

## 2. Split the data before testing anything

Suppose we have data from 2020 through 2025. We might reserve 2025 for a final test and use the earlier data for development. The dates here are illustrative; real configurations choose specific boundaries.

Inside development, the program uses consecutive evaluation periods. For each period, it trains only on earlier data, evaluates on the next period, then expands the training data and repeats. This is called **walk-forward evaluation**.

```mermaid
flowchart TD
    A["All historical data"] --> B["Development data"]
    A --> C["Final holdout — reserved"]
    B --> D["Earlier training data"]
    B --> E["Next evaluation period"]
    D --> F["Discovery — search for candidates"]
    F --> G["Embargo — time gap"]
    G --> H["Confirmation — retest frozen candidates"]
    H --> I["Train weights and freeze decisions"]
    I --> E
    E --> J["Expand training and repeat"]
```

Within each training period, the first two thirds are used for discovery. A time gap (the **embargo**) separates discovery from confirmation. The gap helps prevent closely related observations from making the two samples look more independent than they are. In particular, future-return targets must not run across the phase boundaries.

The later development evaluation tests the whole fitted strategy. It is not the final holdout. Because researchers can examine development results and propose new experiments, the final holdout should not be used until the complete method has been fixed. The reported studies have not reached that stage.

Default scheduling uses four initial years and six-month evaluation periods. Some configurations explicitly use different durations or a market-observation clock.

**Code:** [pipeline.py](../research/general/pipeline.py) loads the development prefix and schedules the outer folds; [selection_pipeline.py](../research/general/selection_pipeline.py) separates discovery from confirmation.

## 3. Decide what constitutes an observation

Raw data are typically minute candles. Different strategies need different ways to construct and sample observations.

- **Time candles:** one observation for each fixed interval of market data.
- **Volume or dollar candles:** observations are formed when enough trading activity accumulates. They may occur at irregular times.
- **CUSUM events:** the cumulative sum of price changes is tracked until a threshold is reached. Only these events are sampled for some predictive tests, rather than treating every nearly identical bar as a separate observation.

For persistent single-instrument forecasts, the bar representation is selected on discovery data and then frozen. CUSUM chooses observations for a predictive test; it does not mean that ordinary trading can happen only at CUSUM events.

Not every strategy uses CUSUM. The BTC/altcoin residual experiment uses synchronized candles so the two prices are aligned. Its predictive test samples first eligible entry events; its backtest follows the actual held position. Session strategies use their own restrictions.

Time also needs a definition. For Nasdaq futures, the configured clock measures observed native rows, with 1,380 rows representing one market-day equivalent. Advancing by a fixed number of observations avoids asking for a price at a time when the exchange is closed. Actual timestamps still matter for cutoffs and execution. Missing crypto prices are not invented to fill gaps.

**Code:** [market_sampling.py](../research/market_sampling.py), [market_clock.py](../research/market_clock.py), [cusum.py](../research/cusum.py), and the strategy adapters in [selection_pipeline.py](../research/general/selection_pipeline.py).

## 4. Test whether a signal predicts returns

At each sampled observation, record the forecast and calculate the return over a specified future window. The forecast must use only data available at its timestamp.

For a simple bullish/bearish signal, imagine that the average next-day return after bullish forecasts is +0.3%, and after bearish forecasts is -0.1%. The difference is +0.4 percentage points. This is one measure of predictive power.

The actual engine uses different statistics depending on the forecast:

- For a binary bullish/bearish forecast, it uses the difference between the two average future returns.
- For a continuously valued forecast, it fits future returns against forecast values using ordinary least squares (a straight-line regression). The reported effect is twice the slope, corresponding to the fitted difference between forecast values -1 and +1.
- For separate bullish and bearish entry signals, it tests each direction's mean signed future return against zero.

The panel target uses the hedge ratio known at entry and normalizes by gross exposure (the total absolute value of the two legs). It is a fixed-horizon price-return measure, not the profit from executing the pair strategy.

### How long should the future window be?

Some experiments declare windows such as 1, 7, 30 and 90 market days. In the residual experiment, the engine first measures how long the strategy tends to hold positions, using the first 20% of discovery. It estimates median holding times, including positions that have not yet closed at the calibration boundary (right-censored observations), using Kaplan–Meier estimation. It then builds a predefined grid around quantiles of those medians, with shorter and longer horizons too.

These durations determine what prediction targets to test. They are not selected by choosing the most profitable horizon afterward. The remaining discovery data are used for the predictive tests.

**Code:** [selection_pipeline.py](../research/general/selection_pipeline.py), [holding_horizons.py](../research/general/holding_horizons.py), [inference.py](../research/general/inference.py).

## 5. Check whether the result could be due to chance

A positive average return difference is not enough. We could obtain a similar result from an uninformative rule just by chance.

There is also a multiple-testing problem: if we try 100 different parameter settings, some may look promising even if none has a real signal. We need to account for all the comparisons, not only the eventual winner.

The engine uses a **centered circular block bootstrap with a maximum-statistic correction (maxT)**. In plain terms:

1. Calculate the observed effect for every planned, testable comparison.
2. Calculate each day's contribution to the estimated effect. Center the contributions so the simulated null is a zero effect.
3. Resample blocks of consecutive days, wrapping around the end of the series. Blocks preserve some of the nearby time dependence; independent random shuffling would discard it.
4. Calculate the resampled statistics, using the same block draws across comparisons. Standardize them using their estimated bootstrap standard errors and record the largest statistic from each draw (the largest absolute value for a two-sided test).
5. Compare each actual statistic to these maxima. The adjusted p-value tells us how often the simulated family produced a statistic at least as extreme, with a finite-sample correction.

This makes the test more demanding than treating the most successful parameter as the only one tested. Default settings use 4,999 draws, seed 42, adjusted p < 0.05 and a positive observed effect. Block lengths depend on the protocol and the prediction horizons.

This does **not** prove a signal is profitable or eliminate all research overfitting. Its validity depends on the data, the bootstrap assumptions and the family of comparisons included. It cannot correct for every idea a researcher considers across many experiments.

**Code:** [inference.py](../research/general/inference.py), especially `test_family`.

## 6. Refine the parameters and validate plateaus

Imagine we test lookbacks of 10, 20, 30, 40 and 50 days. The 30-day setting passes discovery. Instead of assuming 30 is the best, we want to know whether nearby settings also work on later data.

The engine automatically constructs a finer grid around significant settings. It uses their adjacent coarse points and, by default, four new interior points in each neighboring interval. The parameter mapping decides the actual values and removes duplicates (for example after rounding to whole days).

The refined family is frozen before looking at confirmation data. The entire family is tested there, not only the most promising coarse points.

A **plateau** is a contiguous region of settings that pass confirmation. It requires a minimum width (by default 0.4 of one original coarse interval) and at least three distinct points on every numerical axis. Categorical settings remain separate. The representative is near the coordinate midpoint, not the one with the highest observed return.

For example, a significant region from roughly 24 to 36 days gives more confidence in the insensitivity to the lookback than one isolated successful setting at 30 days. It does not prove that the relationship will persist indefinitely.

Crucially, these plateaus are based on **predictive power and adjusted significance, not Sharpe ratio or backtest profit**.

**Code:** [parameter_refinement.py](../research/general/parameter_refinement.py); [selection_pipeline.py](../research/general/selection_pipeline.py).

## 7. Avoid counting nearly identical signals several times

Two signals may both pass confirmation but behave almost identically. Giving both separate portfolio weights could unintentionally double the exposure to the same idea.

The engine calculates signal correlations and groups similar signals. By default, the absolute correlation threshold is 0.8. The grouping rule requires the correlation condition across the members of a group (complete-link grouping), and the engine chooses a representative with the greatest average absolute correlation to the group.

Low correlation is not proof of independence. This is simply a way of reducing particularly obvious duplication.

If discovery finds nothing or no plateau survives confirmation, the engine stays in cash. It does not select the least bad parameter just to keep the backtest running.

**Code:** [forecast_validation.py](../research/general/forecast_validation.py), [signal_study.py](../research/general/signal_study.py).

## 8. Simulate the trading rule

Only after a signal passes the earlier steps does the engine try using it in a trading simulation, if the configuration provides the necessary execution model.

The backtest must know when an order is placed, the size of the position, the rules for closing or resizing it, the price used for execution and the trading costs. It must not choose these by looking at future returns.

For futures, there is an important distinction between the continuous, adjusted series used to study the signal and the actual contract price used to calculate profit or loss. Perpetual pairs account for both legs, modeled trading fees and slippage, actual recorded funding rates and margin rules. If essential execution data is missing, the program reports that it cannot complete the simulation.

The forecast and the trading strategy are different. A forecast may predict a small return correctly but cause many trades costing more than the expected gain.

**Code:** [execution.py](../research/general/execution.py), [barrier_execution.py](../research/general/barrier_execution.py), [futures_execution.py](../research/general/futures_execution.py), [perpetual_sleeves.py](../research/general/perpetual_sleeves.py).

## 9. Combine signals and assets

Suppose three retained signals have values +1, +1 and -1, with nonnegative weights of 0.5, 0.3 and 0.2. Their weighted sum is 0.6. In the asset-specific crypto model, the sign determines which direction to hold the pair and the magnitude determines its intended gross exposure.

How are the weights chosen? The program tests combinations on rolling training windows (234 days in the existing weight method) and averages the best combinations. It also calculates a diagnostic called the probability of backtest overfitting (PBO) using 16 blocks of the training results: it tries all ways to divide those 16 blocks into eight training and eight evaluation blocks, and measures how often the best training candidate ranks in the lower half on the other blocks. These splits are not independent trials. This diagnostic is conditional on the fixed candidate grid; it does not validate the averaged weights or the whole research history.

Equal weighting is the baseline. Trained weights are used for the next evaluation only when there is a successful fit and a paired bootstrap comparison of preceding completed evaluation periods supports them. The first fold has no earlier evaluation, so uses equal weighting. The decision is made before the relevant evaluation period.

The per-asset crypto experiment has two levels:

- First test signals for each eligible asset independently, with extra multiple-testing correction across assets. Train and combine the confirmed signals for that asset.
- Then train capital allocations across the assets using their combined net training ledgers. Capital weights are fixed at the evaluation start and allowed to drift; reallocation is not assumed to be free.

The first layer uses separately simulated signals to train weights, an approximation because trading their combined target can have different costs and returns. Each combined asset ledger accounts for actual modeled changes in its pair quantities. Different asset portfolios do not net their BTC hedges against one another.

**Code:** [weighting.py](../research/general/weighting.py), [sleeve_weights.py](../research/general/sleeve_weights.py), [weight_validation.py](../research/general/weight_validation.py), [asset_portfolios.py](../research/general/asset_portfolios.py).

## 10. Run on the next period and record the results

The fitted parameters, chosen representatives and relevant weights are fixed before the evaluation period starts. The evaluation reports returns **after** modeled costs. The engine can then use that period as history when fitting the next fold.

A report includes configuration and data identifiers, selection tables (including failed tests), trade/accounting summaries, and an equity curve when execution is available. The final reserved holdout is not being used for this process.

For comparing different portfolio policies, the project reports the Sharpe ratio: average excess return relative to the variability of returns, scaled to the chosen annualization basis. Here the risk-free return is treated as zero. Negative Sharpe means average modeled returns were negative, provided return variability is nonzero. A cash-only curve carries no evidence of an edge.

**Code:** [pipeline.py](../research/general/pipeline.py), [execution.py](../research/general/execution.py), [provenance.py](../research/general/provenance.py).

## Pair discovery is a separate research question

Correlation of returns measures whether the two assets tend to move together. It does not imply that their prices maintain a stable difference.

Cointegration asks whether some linear combination of nonstationary price series is stationary. For example, the Engle–Granger test fits a relationship between two log-price series and tests the resulting residual for a unit root. A stationary residual can fluctuate around a stable level even while the two individual series move over time.

The static pair experiment first filters on return correlation, then tests cointegration (in both regression orientations, with additional tests of integration order and correction for many pairs), and retests the frozen candidates on later data. The rolling experiment measures whether recent passes are associated with future stationarity, including under a held-fixed earlier hedge. It does not simulate trades. Even a stationary residual would still require an entry rule, realistic costs and further testing.

**Code:** [pair_discovery.py](../pair_discovery.py), [rolling_pair_discovery.py](../rolling_pair_discovery.py).

## Engineering choices

The numerical research is expensive. Independent calculations can run in parallel, and large temporary arrays can be backed by disk rather than held entirely in RAM. Some repeated execution and weight-search calculations use compiled C++ code. Completed stages save checkpoints so interruptions need not restart the entire experiment. Before reuse, the program checks data, settings, code and other recorded identities that matter to that stage.

These checks reduce accidental reuse of incompatible results; they do not prove the data are authentic or offer tamper-proof security. They also do not guarantee that the program cannot run out of memory.

**Code:** [runtime.py](../research/general/runtime.py), [checkpoints.py](../research/general/checkpoints.py), [ledger_checkpoints.py](../research/general/ledger_checkpoints.py), [fold_resume.py](../research/general/fold_resume.py).

## What this project does not establish

- The models approximate execution; they do not reproduce the exchange order book, queue position, latency, market impact or all intrabar risks.
- Significance and parameter robustness are not guarantees of profit.
- Repeated experiments can bias a researcher's decisions even when each individual experiment adjusts for multiple comparisons.
- None of the reported experiments establishes performance on the reserved final holdout.
- Synthetic software tests demonstrate expected behaviour under constructed conditions, not real-world profitability.

The [detailed protocol](../ENGINE_V3.md) records exact settings, special cases and implementation history. When adding a strategy, follow [the engine's research rules](../AGENTS.md) and use the existing shared pipeline rather than creating a second workflow.
