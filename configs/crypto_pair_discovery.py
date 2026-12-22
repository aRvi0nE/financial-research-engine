"""Exploratory pair-universe screen; no trading or strategy tuning."""
from configs.btc_residual import ROOT, STUDY, DELISTINGS, LOADER, _BASE
from research.general.panel_data import TradeableMinuteParquetPanel
from pair_discovery import PairScreenSpec

PAIR_SCREEN = dict(
    data=ROOT,
    cutoff=_BASE["cutoff"],
    # Reuse the smaller existing hourly cache and the unchanged causal liquidity screen.
    loader=TradeableMinuteParquetPanel(ROOT, LOADER.start, LOADER.cache_dir,
                                       frequency="1h", screen=STUDY.screen, delistings=DELISTINGS),
    spec=PairScreenSpec(frequency="4h", min_correlation=.60, min_history_days=90,
                        adf_lags=6, alpha=.05, discovery_fraction=2/3, embargo_days=84),
    output_dir="results/crypto_pair_discovery",
)
