"""NQ development execution using the unchanged inverse Donchian selection config.

All account and cost values below are hypothetical research assumptions,
not a margin schedule, trading recommendation or broker quote.
"""
from pathlib import Path
import runpy
from research.general.futures_execution import FuturesPortfolio,FuturesSettings

CONFIG=dict(runpy.run_path(str(Path(__file__).with_name("nq_inverse.py")))["CONFIG"])
ROOT=Path("~/nasdaq_continuous/NQ").expanduser()
CONFIG["execution"]=FuturesPortfolio(ROOT/"execution.parquet",ROOT/"rolls.csv",
    FuturesSettings(symbol="NQ",capital_usd=250_000.,max_contracts=1,
        multiplier_usd=20.,tick_size=.25,
        commission_per_side_usd=2.50,extra_slippage_ticks=1.,
        missing_spread_ticks=8.,initial_margin_usd=30_000.,
        maintenance_margin_usd=25_000.,position="long_short"))
