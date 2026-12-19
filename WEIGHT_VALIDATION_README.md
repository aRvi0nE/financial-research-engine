# Weight validation update

Install over the existing WSL project, after automatic_weight_training.zip.
The update replaces only research/general/weighting.py,
research/general/_general_weight_search.cpp and research/general/__init__.py
(the public import is unchanged), and adds research/general/weight_validation.py.
No strategy definitions, forecast selection, data or sampling settings change.

Run from the existing project directory with its virtual environment active:

    python run_engine.py --stage development

The existing forecast results are reused when their identity is unchanged.
The old weight results do not contain the PBO block statistics, so weight
searches need to run once again. New results have a separate cache identity.
Later matching runs reuse these results. The C++ worker calculates PBO block
statistics during the same fixed-weight simulations needed for weight fitting;
it does not backtest each weight grid a second time. As before, g++ in WSL
is required; no new Python dependencies.

## Sequence (unchanged signal research, new weight gate)

1. On the historical data available at the start of each evaluation period,
   the existing engine selects forecasts using its predictive-power,
   plateau and correlation procedures.
2. Fit weights using the existing grid and rolling 234-calendar-day windows;
   average the best-fitting weight vectors. The weight search fits only
   unlevered targets, using modeled transaction costs and, if enabled,
   short borrowing/margin. Fewer than two signals or insufficient fitting
   history means no fit and equal weights (cash if zero signals).
3. Calculate PBO of the grid search on that fitting history.
4. Evaluate two continuous shadow portfolios over the same future days:
   equal weights and fitted weights (equal fallback if no fit). The weights
   for each evaluation period were fitted before that period began.
5. At the start of an evaluation period test the Sharpe difference using
   ONLY shadow returns from completed earlier periods. Choose fitted
   weights if their net Sharpe is significantly higher at the nominal
   one-sided 5% level; otherwise choose equal weights. PBO is diagnostic,
   not an additional pass/fail threshold. No future weights or returns
   are used for that decision. The first fold uses equal weights.
6. If the holdout stage is requested later, use the policy choice from the
   complete development comparison, fixed before opening holdout prices.
   Numerical weight fits still update at scheduled times, using historical
   data. No holdout performance determines which weight policy is used.

## PBO (probability of backtest overfitting)

For every fixed candidate weight vector in the fitting grid, calculate its
continuous net daily returns. Split these returns into 16 equal-length
chronological blocks (leave out up to 15 earliest days only when computing
PBO scores). Test each of the 12,870 possible choices of eight blocks as
the first half and the remaining eight as the second half. On the first
half, choose the weight vector with the largest net annualized Sharpe;
rank that same vector against the entire grid on the second half. The
PBO is the proportion of choices for which the winner's second-half rank
is at or below the median. Tied first-half winners contribute equally;
tied second-half ranks are averaged, using the existing tolerance of 1e-10.
The earlier convention of zero Sharpe for constant returns is retained.
For long-short liquidation, include the realized liquidation-day closing
loss, followed by zero returns in cash (if ruined, absorbing zero equity
with subsequent zero returns for scoring only). The original window
weight-search exclusion of liquidated candidates is unchanged. PBO
includes all fixed candidates rather than selecting survivors after seeing
their path. Nonfinite candidate returns make PBO not testable.

This is the same fixed-grid PBO question as the earlier diagnostic:
does the best historical weight vector retain a high rank elsewhere?
It is NOT the probability that the averaged-weight policy or a strategy
will fail. The block splits overlap and are not independent trials.
The diagnostic is conditional on the forecasts already selected.

Reference: Bailey, Borwein, Lopez de Prado and Zhu, "The Probability of
Backtest Overfitting", Journal of Computational Finance (2017),
doi:10.21314/JCF.2016.322.

## Statistical comparison of the two weight policies

For each completed evaluation day, take the pair of daily percentage
returns from the two net equity curves (including modeled costs). Define
the observed difference D as annualized Sharpe of trained weights minus
annualized Sharpe of equal weights (daily mean / sample standard deviation
times sqrt(365), zero risk-free rate). The null hypothesis is that fitted
weights do not improve expected Sharpe.

Preserve each pair, so the two returns are never independently shuffled.
Use a circular consecutive-day block bootstrap. Estimate block length
from the serial dependence of the difference's delta-method influence
series using a flat-top autocovariance plug-in, with a circular-block
constant, rounded up and capped at ceil(3 sqrt(n)). No block length is
selected based on the p-value. Require at least eight effective blocks,
a conservative computational eligibility rule rather than a universal
statistical requirement.

Estimate the original standard error SE via overlapping circular block
sums of the influence series. In each of 4,999 bootstrap draws (fixed seed
42), sample block starting days with replacement, retain each consecutive
block (wrap at the end), concatenate and truncate to n days. Calculate the
new Sharpe difference D* and a new standard error SE* from block sums of
the resampled influence values. The test statistic is (D* - D) / SE*;
compare against D / SE. The one-sided p-value is the fraction of these
centered standardized draws at least as large as D / SE, using the plus-one
numerator and denominator correction. The lower 95% bound is D minus SE
times the conservative 95th percentile of those standardized draws.
Undefined bootstrap statistics count against rejection. No comparison,
identical daily returns, undefined uncertainty, ruin or insufficient
effective blocks cannot justify fitted weights.

Only use fitted weights when D > 0, p < 0.05 and the lower bound is
positive. Each p-value is nominal for its own decision, not a simultaneous
guarantee over all decision dates or all research projects. These are
historical tests, not guarantees of future profitability. Persistent
regime changes can invalidate bootstrap approximations.

References: Ledoit and Wolf, "Robust performance hypothesis testing with
the Sharpe ratio", Journal of Empirical Finance 15 (2008), 850–859,
doi:10.1016/j.jempfin.2008.03.002. Politis and White (2004), "Automatic
Block-Length Selection for the Dependent Bootstrap", Econometric Reviews
23, 53–70; Patton, Politis and White (2009), correction, Econometric
Reviews 28, 372–375. The implementation is an adaptation of the
studentized paired bootstrap, using a plug-in selector and block-sum
standard errors rather than Ledoit and Wolf's exact bandwidth and
coverage-calibration algorithm.

## Outputs

The existing comparison graph, daily.csv, weight_comparison_daily.csv
and weight_decisions.csv remain available. Summary.json includes the
chosen policy, the net Sharpe gap, its p-value, lower bound and block
length. Each fitted fold's directory contains weights.json,
weight_windows.csv, pbo_summary.json, pbo_histogram.png, pbo_splits.csv
and pbo_rank_histogram.csv when PBO is testable.

Only static Python and C++ syntax checks were performed before delivery.
No backtests, Monte Carlo experiments or runtime validation were executed.
