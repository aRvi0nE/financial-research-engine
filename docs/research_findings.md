# Development research findings

[Return to README](../README.md)

**None of the tested strategies established a profitable trading rule that was ready for the final reserved test.** Some signals failed statistical confirmation, some predicted returns but lost money in the simulated trading, and some price relationships did not reliably persist. These results tell us about the experiments we ran, not whether all systematic trading is impossible.

These figures are transcribed from the project's historical local development-run summaries supplied during the research project. They are not new market backtests performed for this documentation revision. The underlying market archives and full private result directories are not distributed with the source. Summary identifiers are given below so the original artifacts can be located. The synthetic demo in the README is separate from all results here.

## 1. Predictive power versus executable performance

The inverse Donchian experiment on NQ is exploratory: its direction was selected after inspecting prior development results.

| NQ inverse study | Net Sharpe |
| --- | ---: |
| Walk-forward selected policy | -0.173 |
| Equal-weight policy | -0.173 |
| Trained-weight policy | -0.058 |
| Buy and hold | 0.614 |

The 17-fold report is development-only, with an exclusive holdout cutoff of 2023-07-28 06:50:24 UTC. Early folds with insufficient history remained in cash. The benchmark and strategy are modeled under the configured hypothetical account/contract assumptions, not realized brokerage performance.

## 2. BTC-hedged residual mean reversion

The idea was to estimate how much an altcoin normally moves when Bitcoin moves, using a rolling regression. If the altcoin moved unusually far relative to this estimated relationship, would it move back toward it? The residual is the part of its return not explained by that fitted relationship. Bullish and bearish entry events were tested separately. The pooled bullish hypothesis survived statistical discovery and local confirmation in all three development folds:

| Fold | Coarse passes | Frozen refinement comparisons | Confirmation passes | Plateaus | Representatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 88 | 2,589 | 996 | 30 | 26 |
| 2 | 119 | 3,175 | 1,643 | 51 | 32 |
| 3 | 90 | 2,091 | 900 | 38 | 31 |

Counts are hypothesis or representative counts as reported by the engine, not independent profitable trades. The bearish track produced no discovery seeds in any fold and appropriately held cash.

The asset-specific alternative fitted signals per asset instead of pooling the predictive tests, correcting across the historical roster and then training asset-level allocations. It retained 3, 1 and 0 assets across the three folds (5, 3 and 0 representatives, respectively).

| Development execution (Jan 2024–Jul 2025) | Selected policy Sharpe | Equal Sharpe | Trained Sharpe |
| --- | ---: | ---: | ---: |
| Pooled bullish residual | -4.801 | -11.563 | -3.614 |
| Asset-specific residual | -4.790 | -4.921 | -1.941 |

All of these real-market summaries reported `holdout_evaluated: false`. Neither weighting approach established a positive net edge in these experiments. Passing the significance test across nearby parameter values was not enough to make trading profitable.

One concrete diagnostic from the asset-level evaluation ledger: DOTUSDT's equal-weight model in fold 1 reported +4.13% gross price P&L relative to starting equity, 10.53% trading cost, negligible net funding received and ending equity 0.9361. Frequent trading erased the gross price gain under the provisional 0.1% per-leg transaction cost assumption (10 basis points). This does not establish that the real-world edge would survive lower costs, nor does it mean all losses were caused by commissions.

## 3. Correlation and cointegration screening

The next experiment searched historically eligible crypto pairs rather than always using BTC as the hedge. It required positive return correlation, separately tested log-price cointegration in both regression orientations, adjusted for testing many pairs, checked that the hedge coefficient was positive and that both price series were consistent with the assumptions of the cointegration test (their differences are stationary but the levels are not), then retested only the selected pairs on later data.

| Fold | Possible pairs | Correlation passes | Tested | Raw significant | Adjusted significant | Discovery passes incl. gates | Confirmation passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6,328 | 2,709 | 2,698 | 485 | 1 | 1 | 0 |
| 2 | 7,875 | 2,974 | 2,966 | 514 | 1 | 1 | 0 |
| 3 | 9,870 | 3,193 | 3,185 | 725 | 3 | 2 | 0 |

Zero pairs survived chronological confirmation. Hundreds of tests appeared significant before the full correction for testing many pairs. Only a few passed that correction and the other selection rules, and none survived the later confirmation. The three historical training folds overlap and their counts must not be interpreted as independent repetitions.

## 4. Rolling cointegration persistence

A separate diagnostic investigated whether a recent cointegration pass identified pairs with a stationary future spread. It computed 64 rolling snapshots overall; the table below refers only to the development-evaluation portion and the forward Augmented Dickey–Fuller (ADF) test of the spread calculated using a hedge ratio estimated in the past and then held fixed.

| Past → future window | Recent nominal pass: future passes/testable | Recent nominal fail: future passes/testable |
| --- | ---: | ---: |
| 90d → 30d | 7/65 (10.77%) | 154/1,642 (9.38%) |
| 90d → 90d | 3/19 (15.79%) | 36/425 (8.47%) |
| 180d → 30d | 6/84 (7.14%) | 107/1,035 (10.34%) |
| 180d → 90d | 1/7 (14.29%) | 18/280 (6.43%) |

The success rates are inconsistent across lookbacks and some groups that passed the earlier test are tiny. Shared assets, repeated tests and overlapping past windows prevent an independent-trials interpretation. Re-estimation of hedge ratios was evaluated separately; passing a stationarity test after re-estimation is not evidence that a frozen tradable hedge remains stable. These diagnostics did not justify promoting the static screen into a trading system.

## 5. Lessons and limitations

- Statistical effects can coexist with negative execution returns, and the scale of turnover matters.
- Correct family accounting and chronological confirmation can reject apparently attractive parameter settings or pairs.
- Cross-asset allocation cannot repair an unreliable underlying signal by itself.
- Historical data quality (missing candles, inactive contracts, quote availability, funding and delistings) can block an otherwise testable strategy. The engine records these instead of inventing prices or trades.
- A strategy's results depend on its hypotheses, data, costs and execution rules. This exploration does not rule out other statistical-arbitrage strategies, instruments or execution approaches.

The next research phase would require a separately defined hypothesis and a frozen validation plan. The final holdouts were not used for these reported studies.

## Source artifact index

Original user-exported run summaries (local, not shipped with the source):

| Experiment | Summary identifier |
| --- | --- |
| NQ inverse development execution | `summary(20261221-023445).json` |
| Pooled bullish crypto | `summary(20261222-023435).json` |
| Pooled bearish crypto | `summary(20261222-025503).json` |
| Asset-specific crypto | `summary(20261222-033416).json` |
| Static pairs | `summary(20261222-120029).json` |
| Rolling pair diagnostic | `summary(20261222-122501).json` |

The DOT example is from the local fold-01 `assets/DOTUSDT/evaluation_execution/combined_ledger_summary.json` output. This is a compact research record, not a reproduction bundle for the private market data or a statement of independent audit.
