# Architecture and research methodology

[Return to README](../README.md) · [Detailed protocol](../ENGINE_V3.md)

The engine keeps the **predictive-power question** separate from the **economic trading question**. A forecast may be statistically significant yet fail when translated into held positions, turnover, funding and execution. Conversely, an attractive historical equity curve is not permission to bypass the predictive-power and confirmation gates.

## 1. Components and ownership

```mermaid
flowchart LR
    Config["configs/"] --> CLI["run_engine.py"]
    CLI --> Engine["general/pipeline.py"]
    Data["Data loaders, clocks, sampling"] --> Engine
    Strategy["strategies/ + spec"] --> Selection["selection_pipeline.py"]
    Engine --> Selection
    Selection --> Inference["inference + refinement + grouping"]
    Selection --> Execution["Execution adapters"]
    Execution --> Weights["Weight fit and validation"]
    Weights --> Reports["Fold ledgers, manifest and summary"]
    Inference --> Checkpoints["Verified checkpoints"]
    Execution --> Checkpoints
```

| Responsibility | Implementation |
| --- | --- |
| Public strategy/parameter declarations | [spec.py](../research/general/spec.py), [config.py](../research/general/config.py) |
| Fold orchestration, execution selection | [pipeline.py](../research/general/pipeline.py) |
| Persistent, session and panel selection adapters | [selection_pipeline.py](../research/general/selection_pipeline.py) |
| Sampling, financial time and event construction | [market_sampling.py](../research/market_sampling.py), [market_clock.py](../research/market_clock.py), [cusum.py](../research/cusum.py) |
| Adaptive target horizons | [holding_horizons.py](../research/general/holding_horizons.py) |
| Joint inference and refinement | [inference.py](../research/general/inference.py), [parameter_refinement.py](../research/general/parameter_refinement.py) |
| Signal grouping and forecasts | [signal_study.py](../research/general/signal_study.py), [forecasts.py](../research/general/forecasts.py) |
| Execution and allocation | [execution.py](../research/general/execution.py), [barrier_execution.py](../research/general/barrier_execution.py), [futures_execution.py](../research/general/futures_execution.py), [perpetual_sleeves.py](../research/general/perpetual_sleeves.py), [asset_portfolios.py](../research/general/asset_portfolios.py) |
| Weight search and evaluation | [weighting.py](../research/general/weighting.py), [sleeve_weights.py](../research/general/sleeve_weights.py), [weight_validation.py](../research/general/weight_validation.py) |
| Resources, persistence and audit | [runtime.py](../research/general/runtime.py), [provenance.py](../research/general/provenance.py), [checkpoints.py](../research/general/checkpoints.py), [ledger_checkpoints.py](../research/general/ledger_checkpoints.py), [fold_resume.py](../research/general/fold_resume.py) |

## 2. Chronology and observations

The exclusive final holdout boundary is specified before a run. Development observations and targets must end before it; all fold fitting and evaluation is inside development. The engine normally uses expanding training prefixes and subsequent disjoint evaluation intervals (four years and six months by default, configurable). Within a training prefix, the first two thirds are discovery, followed by an embargo and confirmation. Targets cannot cross phase boundaries. Real UTC timestamps remain available for execution and reporting.

A research clock can measure native observed rows rather than elapsed calendar time. NQ's configured market-day equivalent is 1,380 observed native rows. Weekends and market closures are not fabricated observations or missing calendar endpoints. Session-restricted strategies instead have actual-time eligibility/deadlines. Synchronized crypto candles use a 24/7 UTC grid; their missing prices are not filled.

Observation construction depends on the strategy:

- Persistent single-instrument forecasts: select a bar representation on discovery using the existing sampling diagnostics; freeze it and construct a common CUSUM sample. CUSUM chooses evaluation events, not necessarily trading entries.
- Session strategies: providers specify causal observations and session constraints.
- BTC-hedged panel strategies: synchronized bars keep both legs aligned. First eligible entry events are tested, while execution follows held signals. Independently sampled volume/CUSUM bars are not imposed on these pairs.

For holding-time calibration, the first 20% of discovery estimates duration distributions (including right-censoring using Kaplan–Meier). Median duration estimates across configurations inform a predefined horizon grid per representation and side. The horizon plan is frozen before discovery inference; distant horizons are included alongside the duration-based ones. This calibrates the prediction experiment without selecting horizons by realized profit.

## 3. Predictive-power discovery

A directional binary contrast compares conditional mean future returns; continuous forecasts use twice the fitted OLS slope. Sparse signals can test bullish versus zero and bearish versus zero independently, with the appropriate directional sign. A fixed-horizon response is not a strategy exit or a net trading return. The panel target uses the lagged entry hedge beta and unit gross notional; it does not charge execution costs.

The default inference uses centered circular block-bootstrap joint maxT (4,999 draws, seed 42, adjusted alpha 0.05). The block length is at least the declared minimum and is increased for longer target horizons as specified by the protocol. Simultaneous hypotheses include representations, parameters, horizons and the configured contrasts. Batch computations reduce joint maxima before assigning p-values; worker batches are not independent testing families.

Only qualifying discovery settings seed the next stage. The optional two-sided alternative and all other exceptions must be declared in the protocol, not chosen after looking at results. The inverse NQ strategy is explicitly exploratory because its direction was selected using previous development data.

## 4. Refinement and plateau validation

For every significant coarse seed, the engine proposes adjacent coarse settings and four interior subdivisions of each neighboring interval. The parameter axis's coordinate mapping determines the actual tested values, with integer mappings deduplicated. It unions these neighborhoods, freezes the complete comparison family and tests it on later confirmation data.

A plateau is a contiguous region of qualifying refined settings, with at least three distinct points and minimum span of 0.4 original coarse intervals on each numeric axis. Representatives are selected by coordinate midpoint rather than the largest effect. The local geometry is strategy-declared; non-numeric axes remain separate. The surface being validated here is **predictive power and adjusted significance, not Sharpe ratio**.

Confirmed representatives are grouped using absolute signal correlation (default threshold 0.8), complete-link grouping and representative selection. Correlation is a redundancy diagnostic, not proof of independent information or profitability. No coarse winner may skip confirmation.

## 5. Execution and portfolio construction

The configured execution adapter determines the actual orders, constraints and accounting. Without adequate execution inputs the engine reports a blocked or selection-only result; no confirmed signal means cash. Selection-only tests are not backtests.

Spot employs fractionally sized exposure; futures use raw prices and contract specifications, not ratio-adjusted research prices. Perpetual models include two legs, costs based on turnover, realized historical funding rates and explicit missing-data/contract-lifecycle rules. Future mark availability and fill assumptions remain limitations.

Nonnegative signal weights are fitted on rolling training windows (234 days in the existing weight method), averaging grid winners. A 16-block CSCV probability-of-backtest-overfitting diagnostic is conditional on the trained candidate family. It is not a global correction for every exploratory experiment. The strategy policy chooses trained weights only if a successful fit and the paired bootstrap comparison of preceding completed evaluation folds support them; otherwise equal weights are used. The first fold has no earlier evaluation, so uses equal. All policy choices are frozen before the relevant evaluation.

Asset-specific residual research adds two layers:

1. Each eligible historical asset is selected and tested on its own prefix; the per-asset maxT family is further corrected across the frozen asset roster. Bullish and bearish hypotheses remain distinct. Confirmed and nonredundant signals form an asset-level model.
2. Within each asset, the weighted sum of held signals determines net direction and gross pair exposure. The combined ledger resizes only on target changes and charges actual modeled quantity changes. Then capital weights are trained using the **actual net combined training asset ledgers**, frozen and allowed to drift through evaluation. The first-layer standalone-sleeve training objective is a surrogate for the nonlinear combined execution.

The asset-level model does not net BTC exposure across different asset portfolios. Capital is not freely redistributed each day. Missing required evaluation data cannot be silently removed after viewing P&L.

## 6. Other research routes

The pair-screen routes are upstream diagnostics, separate from the mandatory directional pipeline. The static route examines all historically eligible unordered pairs, filters on positive return correlation, applies Engle–Granger in both orientations plus I(1)-compatibility diagnostics and multiplicity correction, and confirms only frozen survivors chronologically. The rolling route asks whether recent cointegration is associated with later stationarity under a frozen hedge or re-estimated hedge. Shared assets and overlapping past windows prevent treating all pairs as independent observations. Neither route executes trades.

## 7. Extending the engine

Start from [the synthetic configuration](../configs/demo_synthetic.py) for a minimal persistent forecast or [the residual configuration](../configs/btc_residual.py) for synchronized panel data.

- Implement a causal forecast with strategy code in `strategies/`. Use the existing `StrategySpec` and `ParameterSweep` interface, `SessionStrategy`, or the existing `PanelStrategy` adapter in `selection_pipeline.py`.
- Declare parameters, representations, coordinate mappings, restrictions, research clock, horizons, fold policy and execution inputs in a configuration. Use the existing public CLI.
- Test positive selection, no-selection cash behavior, chronology and the new execution/accounting branch. Do not fork the common selection pipeline or weaken a gate to rescue an experimental result.

The detailed [protocol](../ENGINE_V3.md) includes additional implementation and revision-specific rules. The [research contract](../AGENTS.md) is normative for modifications.

## Limitations

This is a research prototype, not an exchange emulator, live execution system or general-purpose event-driven matching engine. Cost proxies, funding valuation and margin checks do not capture all market impact, latency, intrabar liquidation or fill uncertainty. Development results are not final holdout evidence; repeated exploratory research carries additional selection risk even with within-family multiple-testing correction. Provenance checks aid reproducibility but are not an authentication or tamper-proof security mechanism.
