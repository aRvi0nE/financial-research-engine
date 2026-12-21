# Financial research engine

The one supported directional-research command is:

```bash
source .venv/bin/activate
python run_engine.py --config configs/nq_inverse.py
```

See [ENGINE_V3.md](ENGINE_V3.md) for the methodology, configuration contract,
execution requirements, limitations, and verification instructions.
See [AGENTS.md](AGENTS.md) for mandatory engineering and research rules.
Upstream data construction and quality diagnostics are separate from strategy
research. See [FUTURES_CANDLE_COVERAGE.md](FUTURES_CANDLE_COVERAGE.md).

Previous research runners, obsolete modules and historical documentation are
preserved in Git history, not as alternative runnable research pipelines.
