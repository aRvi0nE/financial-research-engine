# Financial Research Engine

A personal Python/C++ project for testing trading ideas against historical market data.

The main question is simple: **does a rule that looks promising in historical data still work on later data, after accounting for chance and trading costs?**

The engine automates the process so different strategies can be tested using the same research rules. I developed the project through iterative experiments, with AI-assisted programming and documentation. The aim was to learn how to test hypotheses rigorously, not to produce an attractive backtest at any cost.

This is a research prototype, not a live trading system. The experiments reported here did not establish a profitable strategy after modeled costs. The final reserved test datasets have not been evaluated by these runs.

## How it works

The same research pipeline is used for each directional trading idea:

```mermaid
flowchart TD
    A["Historical prices and trading rule"] --> B["Set aside final test data"]
    B --> C["Search a broad range of parameters"]
    C --> D["Check if the forecasts outperform chance"]
    D --> E["Test nearby parameters on later data"]
    E --> F["Keep stable regions and remove similar signals"]
    F --> G["Simulate trades and train signal weights"]
    G --> H["Evaluate on the next period"]
    H --> I["Advance the training window and repeat"]
    D -. "Nothing passes" .-> J["Stay in cash"]
    E -. "Nothing passes" .-> J
```

For example, consider a rule that predicts rising prices after a breakout above a previous high. We want to know whether the forecasts are actually associated with higher future returns. If they are, we check nearby lookback lengths on new data rather than simply choosing the best-looking number. Only then do we simulate the orders, costs and portfolio returns.

The **[methodology walkthrough](docs/architecture.md)** explains each step, the reason for it, and the code that implements it. The [research findings](docs/research_findings.md) show what happened in actual experiments.

## Try it without downloading market data

On Linux or WSL with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
MPLBACKEND=Agg python run_engine.py --config configs/demo_synthetic.py --workers 1 --no-checkpoints
```

This example creates artificial prices that tend to move in the same direction for several bars. It tries two forecasts:

- One predicts the direction of the previous price change. It finds a region of statistically significant parameters and reaches the execution stage.
- The other always gives the same forecast. It cannot distinguish rising from falling prices, so the engine stays in cash.

Reports and plots are written under `results/demo_synthetic/`.

![Synthetic confirmation results and equity for the two controls](docs/images/synthetic_controls.png)

*These are actual outputs of the synthetic demonstration. The price process was deliberately constructed to contain a predictable pattern. This example tests the software, not the profitability of real trading strategies.*

## Experiments

Every configuration runs through the command `python run_engine.py --config configs/<file>.py`.

| Configuration | Question |
| --- | --- |
| [demo_synthetic.py](configs/demo_synthetic.py) | Does the software accept an informative artificial signal and reject a constant one? |
| [btc_donchian.py](configs/btc_donchian.py) | Do breakouts in Bitcoin predict future returns? |
| [btc_intraday.py](configs/btc_intraday.py) | Does an intraday trend signal predict returns, and how does fixed-stop trading perform? |
| [nq_inverse.py](configs/nq_inverse.py) | Does the opposite of the original breakout signal predict Nasdaq futures returns? (Exploratory; no execution.) |
| [nq_inverse_backtest.py](configs/nq_inverse_backtest.py) | How does that signal perform when trading modeled futures contracts? |
| [btc_residual.py](configs/btc_residual.py) | Do altcoins revert toward their relationship with BTC? |
| [btc_residual_assets.py](configs/btc_residual_assets.py) | Does testing and weighting each altcoin separately improve results? |
| [crypto_pair_discovery.py](configs/crypto_pair_discovery.py) | Which historically available pairs have a stationary price relationship that survives confirmation? |
| [crypto_rolling_pairs.py](configs/crypto_rolling_pairs.py) | Does recent cointegration persist into the next period? |

The last two are statistical studies of pairs, not trading simulations. The market experiments need local datasets; see [data setup and operations](docs/data_and_operations.md).

## Where the code lives

| Location | Purpose |
| --- | --- |
| `run_engine.py` | Read a configuration and start the appropriate experiment. |
| `configs/` | Choose the strategy, parameters, data and research settings. |
| `strategies/` | Define how a strategy generates signals. |
| `research/general/` | Run the common tests, select signals, simulate trades and combine portfolios. |
| `research/` | Load prices, construct candles and select observations. |
| `pair_discovery.py`, `rolling_pair_discovery.py` | Study price relationships between pairs. |
| `tests/` | Check that the software behaves as intended. |
| `docs/` | Explain the method, operation and results. |

Large experiments use parallel workers, temporary arrays stored on disk, and C++ functions for some time-consuming calculations. The program saves completed stages and checks that their inputs still match before reusing them.

## Run the tests

Install a C++ compiler with OpenMP (such as `g++` on Ubuntu), then:

```bash
python -m pip install -r requirements-test.txt
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The [GitHub Actions workflow](.github/workflows/ci.yml) is configured to run the tests and save the synthetic example's reports. Tests check software behaviour; passing them does not establish a trading edge.

## Further reading

- [How the research method works](docs/architecture.md) — start here.
- [Data and operations](docs/data_and_operations.md) — input formats, running experiments and resuming interrupted runs.
- [What the experiments found](docs/research_findings.md) — including negative results.
- [Detailed protocol and implementation history](ENGINE_V3.md) — exact settings, exceptions and changes over time.
- [Futures data coverage](FUTURES_CANDLE_COVERAGE.md) — data quality problems and handling.
- [Rules for changing the engine](AGENTS.md) — safeguards used when developing new features.

Raw market data, generated results and local caches are not committed to this repository.
