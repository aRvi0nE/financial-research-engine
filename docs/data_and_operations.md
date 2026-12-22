# Data, execution and operation

[Return to README](../README.md)

## Environment

The demo uses artificial prices and needs only the fixed package versions in [requirements-demo.txt](../requirements-demo.txt). For market research install [requirements.txt](../requirements.txt); [requirements-test.txt](../requirements-test.txt) also includes the optional pair-discovery and futures-session dependencies. Linux/WSL with Python 3.12 and g++ with OpenMP is the recommended full environment. The program compiles its C++ calculation functions locally when needed.

None of the configurations need exchange credentials for historical research. Configurations are **executable Python files** loaded by the command-line program; run only source that you trust.

## Data layout

### Single instrument

CSV inputs use sorted, unique completed-observation timestamps in UTC and positive `close` prices. Numeric timestamps require an explicit timestamp unit; `open_time_us` is the supported alternative for minute opening times (the loader adds one minute). Depending on the provider, include `open`, `high`, `low`, `volume`, `quote_volume` and other sampling fields as required. The existing loaders also recognize supported timestamp formats; inspect [research/data.py](../research/data.py) and [research/prices.py](../research/prices.py) before changing a schema.

The BTC examples reference a previously generated local split directory. It must contain `train.csv` and `summary.json` with a `training` object containing `exclusive_cutoff`, `rows`, `start` and `end`; this is not data supplied by the repo. For a raw input specify the exclusive cutoff in the configuration. Development is never allowed to extend into the reserved holdout. A path override alone does not adjust the research protocol:

```bash
python run_engine.py --config configs/btc_donchian.py --data /path/to/compatible_split
```

### Binance USDT perpetual panels

The historical project used the Hugging Face dataset `ismatsamadov/binance-usdt-archive`. This repo does not redistribute its contents, verify its completeness, or guarantee its availability. The existing configurations expect:

| Local location | Required data |
| --- | --- |
| `~/crypto_raw/um_klines_1m/` | Parquet: `symbol`, UTC timestamp `open_time`, `close`, `quote_volume` |
| `~/crypto_raw/um_funding/` | Historical funding records with symbol, funding time, interval and rate |

See [panel_data.py](../research/general/panel_data.py) and [perpetual_sleeves.py](../research/general/perpetual_sleeves.py) for validation and required types. Minute opening timestamps are converted to completed bar times. Native 5-minute and coarser candles must be complete; zero-volume bars are not executable prices. The loader uses hourly data to rank assets by their trading volume from earlier days. This ranking is made daily and determines which assets are eligible. The faster candle series preserves that historical eligibility; later rankings do not change who was eligible earlier.

The residual and pair diagnostics seal the exclusive cutoff at 2025-07-03 00:00 UTC. Known delisting notices and settlement dates are part of the configuration, but are not a complete historical contract master. Missing funding/price histories must remain explicit rather than guessed. If a funding payment is due and the held leg has no traded price at that time, the model may use its latest observed traded close to estimate the payment. It records when this happens. That price cannot be used to fill an order.

The existing perpetual model uses 0.05% modeled fee + 0.05% modeled slippage per leg per transaction (5 + 5 basis points), actual archived funding, capital normalized to one, and an assumed fill at the next completed native candle close. They are provisional assumptions, not an exchange fee schedule or a fill guarantee.

### Nasdaq futures

Raw NT8 parquet inputs for the existing builder:

```text
~/nasdaq_raw/minute/
  Last/NQ_MM-YY/*.parquet
  Bid/NQ_MM-YY/*.parquet
  Ask/NQ_MM-YY/*.parquet
```

Fields include `utc_us` (completed-minute UTC microseconds), OHLC and volume. Build the continuous research series and the independent execution ledger:

```bash
python build_nasdaq_series.py --self-test
python build_nasdaq_series.py --root ~/nasdaq_raw --out ~/nasdaq_continuous --symbols NQ
```

The builder writes `NQ/NQ_1m.csv` (forward-ratio-adjusted research series), `execution.parquet` (raw active contracts and observed quote closes), `rolls.csv` and a data summary. The inverse config uses 2023-07-28 06:50:24 UTC as exclusive cutoff. The execution config specifies hypothetical NQ capital, multiplier, tick, margin, commissions and slippage.

Adjusted prices are not executable prices. Asynchronous bid/ask closes are only quote proxies. MNQ/NNQ schedules are not interchangeable execution mappings for NQ signals. See the [coverage audit](../FUTURES_CANDLE_COVERAGE.md) and [builder](../build_nasdaq_series.py) for the actual roll convention and gap policy.

## Reproducing the README figure

For a fresh, empty demo result location, generate the controls and render their
reports outside the existing results:

```bash
MPLBACKEND=Agg python run_engine.py --config configs/demo_synthetic.py --workers 1 --no-checkpoints --output-dir results/doc_demo
MPLBACKEND=Agg python docs/make_demo_figure.py results/doc_demo
```

The figure helper requires exactly one completed run per control at that location.
Choose a new directory when regenerating it.

## Running experiments

Run from the root with the activated environment. Use `python run_engine.py --help` for option syntax.

```bash
python run_engine.py --config configs/btc_residual.py --track bullish
python run_engine.py --config configs/btc_residual.py --track bearish
python run_engine.py --config configs/btc_residual_assets.py
python run_engine.py --config configs/crypto_pair_discovery.py
python run_engine.py --config configs/crypto_rolling_pairs.py
```

Without `--track` the configured tracks run automatically. `--data` overrides the primary data location only; other inputs (funding, raw ledgers, rolls) are declared separately. Use `--output-dir` to change the result destination.

### Memory and restart

The runtime defaults to a limit on parallel CPU workers based on available RAM, capped at eight. Below 6 GiB it uses one worker, below 12 GiB at most two, and below 20 GiB at most four. `--workers N` overrides this, but can cause out-of-memory termination. Large synchronized price arrays can be stored on disk instead of entirely in RAM; leave adequate disk space and put `--scratch-dir` on real disk rather than tmpfs. This limit does not guarantee that the process cannot run out of memory.

By default, selection checkpoints live under `~/.cache/financial_research_engine/research_checkpoints`. The loader also caches development panel data. A panel-cache key depends on source file metadata, reader code and the data configuration; it is not a full raw-archive checksum. The constructed development panel content is separately hashed.

- **Interrupted continuous panel:** rerun the same configuration to reuse compatible shared selection checkpoints. For completed earlier folds, use `--track bullish --resume-run results/btc_residual_multires/bullish/engine_v3_<actual_run_name>` with the original config. Resume checks identities and creates a new run; partial execution may still need recalculation.
- **Asset-specific route:** rerun the same command with the same data/settings; its own managed checkpoint route resumes verified stages. Do not pass the pooled fold-resume arguments.
- **Rolling pair route:** use `--resume-run` with its earlier `rolling_pair_...` directory. Verified completed snapshots are reused.
- **Exact repeatability check:** use `--workers 1 --no-shared-computations --no-checkpoints`. This may be much slower.

The legacy `recover_selection_checkpoints.py` helper is for the specifically audited older selection format, not a way to bypass mismatched inputs. Use only after reading its help and [implementation history](../ENGINE_V3.md).

Saved stages record identifiers derived from the relevant data, configuration, research rules, source code and numerical software environment. The engine compares those identifiers before reuse. Changed source or input may require recomputation. Checksums help detect corrupted or incompatible files; they do not prove who originally produced them.

## Reading reports

A typical directional run produces:

```text
results/<experiment>/engine_v3_<timestamp>/
  manifest.json
  summary.json
  daily.csv                        # when execution results are available
  equity.png
  fold_01/
    frozen_observation_plan.json
    holding_time_calibration.csv   # when adaptive horizons are used
    discovery.csv
    refinement_plan.csv
    refinement_parameters.json
    confirmation.csv
    plateaus.csv
    signal_groups.csv
    selection_summary.json
    fold_summary.json
    training_execution/           # model-specific
    evaluation_execution/         # model-specific
```

Start with `summary.json` and `fold_summary.json`, then check `manifest.json` for exact assumptions. Confirmation reports contain effects and adjusted p-values, not execution Sharpe. A selection with no plateau stays in cash; an unavailable execution input is explicitly flagged. If a necessary fold is blocked, do not interpret a partial equity series as a complete evaluation. Pair-specific report tables and rolling snapshot recovery are described in [ENGINE_V3.md](../ENGINE_V3.md).

Generated data, results, compressed archives, runtime caches and credentials should remain outside the committed source. Report provenance and synthetic fixtures may be committed deliberately as small, non-sensitive documentation artifacts.
