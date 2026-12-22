# Financial Research Engine

**A configuration-driven research toolkit for testing systematic trading hypotheses.**

The project investigates whether a financial signal has statistically defensible predictive power, whether that evidence survives parameter refinement and chronological confirmation, and whether it translates into a feasible strategy after modeled costs. It is designed to reject weak hypotheses rather than report the best-looking backtest.

**Status:** research prototype; development evaluation only. No live trading system, proven profitable strategy, or final holdout validation is claimed.

## Try it without market data

On Linux or WSL, with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
MPLBACKEND=Agg python run_engine.py --config configs/demo_synthetic.py --workers 1 --no-checkpoints
```

The example generates a deterministic price series with deliberately persistent returns and tests two controls through the same public research entry point:

- **Positive control:** an informative, causal forecast; both development folds confirm a local parameter plateau, select a representative and execute it.
- **Negative control:** a constant forecast; there is no testable contrast, so both folds remain in cash.

Reports and plots appear in timestamped directories under `results/demo_synthetic/`. No credentials, market-data download, or external dataset is needed.

![Synthetic demonstration: confirmed parameter region and development equity for both controls](docs/images/synthetic_controls.png)

*Generated from the demo's actual confirmation tables and equity ledgers. Markers identify confirmation settings passing adjusted significance; the left plot is fold 1. The artificial price process deliberately contains a signal; this is a software verification example, not evidence of an investable edge.*

## Research workflow

```mermaid
flowchart TD
    A["Strategy + configuration + historical data"] --> B["Frozen development prefix"]
    B --> C["Chronological discovery"]
    C --> D["Joint predictive-power tests"]
    D --> E["Automatic local parameter refinement"]
    E --> F["Embargoed chronological confirmation"]
    F --> G["Confirmed plateaus and midpoint representatives"]
    G --> H["Signal correlation grouping"]
    H --> I["Cost-aware execution and weight training"]
    I --> J["Walk-forward development evaluation"]
    D -. "No discovery passes" .-> K["Cash"]
    F -. "No confirmed plateau" .-> K
    H -. "Missing execution inputs" .-> L["Explicit blocked status"]
```

For directional research, these steps belong to the shared orchestrator, not to independent strategy scripts. The experiment configuration declares the strategy, parameter geometry, representations, clock, target horizons and execution assumptions. Selection is based on predictive-power statistics; a completed backtest is a separate test of economic viability.

## What is implemented

- **Research integrity:** chronological splits, exclusive holdout boundaries, embargoes, causal observations, centered block-bootstrap maxT correction, automatic local refinement and correlation grouping.
- **Modular strategies:** single-instrument persistent forecasts, session-restricted signals, synchronized multi-asset panels and hierarchical asset portfolios.
- **Execution modeling:** fractional spot exposure, raw-contract futures ledgers with rollover accounting, and perpetual pairs with modeled fees, slippage, funding, quantity changes and margin checks.
- **Portfolio construction:** nonnegative signal weights, rolling fit windows, conditional probability-of-backtest-overfitting diagnostics, prior-evaluation-only comparison of equal and trained weighting policies.
- **Engineering:** bounded process workers, disk-backed arrays, local C++ replay kernels, input/code fingerprints, stage checkpoints, compatible fold recovery and machine-readable reports.
- **Pair research:** correlation and Engle–Granger screening, chronological confirmation and rolling stationarity-persistence diagnostics. These are upstream research diagnostics, not automatically executable strategies.

## Configuration catalogue

All configurations are launched with `python run_engine.py --config configs/<file>.py`.

| Configuration | Experiment |
| --- | --- |
| [demo_synthetic.py](configs/demo_synthetic.py) | Data-free positive and negative controls |
| [btc_donchian.py](configs/btc_donchian.py) | BTC directional Donchian research |
| [btc_intraday.py](configs/btc_intraday.py) | Session trend signal and fixed-stop execution model |
| [nq_inverse.py](configs/nq_inverse.py) | Exploratory inverse Donchian on NQ, selection only |
| [nq_inverse_backtest.py](configs/nq_inverse_backtest.py) | NQ research with separate raw-contract execution |
| [btc_residual.py](configs/btc_residual.py) | BTC-hedged altcoin residuals, separate bullish/bearish tracks |
| [btc_residual_assets.py](configs/btc_residual_assets.py) | Per-asset significance, signal combination and capital allocation |
| [crypto_pair_discovery.py](configs/crypto_pair_discovery.py) | Static pair correlation and cointegration screening |
| [crypto_rolling_pairs.py](configs/crypto_rolling_pairs.py) | Rolling cointegration and frozen-hedge persistence |

Market-data configurations reference local data paths and may require additional dependencies and substantial disk space. Read [data setup and operations](docs/data_and_operations.md) before running them.

## Repository map

| Location | Responsibility |
| --- | --- |
| `run_engine.py` | Public CLI; configuration and route dispatch |
| `configs/` | Experiment settings and audited compatibility records |
| `strategies/` | Causal signal implementations and adapters |
| `research/general/` | Shared selection, inference, execution, allocation, provenance and recovery |
| `research/` | Data normalization, clocks, sampling and futures candle utilities |
| `pair_discovery.py`, `rolling_pair_discovery.py` | Upstream pair diagnostics |
| `tests/` | Synthetic, integration and regression verification |
| `docs/` | Architecture, operation and research outcomes |

## Verification

The full regression environment includes optional Parquet, statistical test and exchange-calendar dependencies. Install a C++ compiler with OpenMP (for example, `g++` on Ubuntu), then:

```bash
python -m pip install -r requirements-test.txt
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The [CI workflow](.github/workflows/ci.yml) runs the suite and uploads the synthetic demo reports. Tests cover chronology, family-wide inference, refinement, cash fallback, execution accounting, native/reference parity and recovery. Synthetic verification is not independent validation on financial data.

## Documentation and results

- [Research architecture and methodology](docs/architecture.md) — how a hypothesis moves from observations to a portfolio.
- [Data and operations](docs/data_and_operations.md) — input schemas, configuration, reports, dependencies and recovery.
- [Development research findings](docs/research_findings.md) — observed negative results and what they do (and do not) establish.
- [Detailed v3 protocol and implementation history](ENGINE_V3.md) — exact rules, numerical assumptions and project evolution.
- [Futures candle coverage](FUTURES_CANDLE_COVERAGE.md) — data quality and quote-support audit.
- [Research-engine contract](AGENTS.md) — constraints to preserve when extending the engine.

The repo deliberately excludes raw market archives, caches and generated backtest reports. Historical experiments identified predictive patterns that did **not** translate into profitable modeled execution, as well as weak cointegration persistence. The final holdouts remain reserved. See the findings for limitations and the evidence supporting those conclusions.
