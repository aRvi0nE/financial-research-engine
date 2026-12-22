"""Independent bullish and bearish BTC-hedged residual reversal tracks.

Shared joint inference and refinement family, separate gates and execution.
"""
from research.general.config import ResearchProtocol
from research.general.selection_pipeline import PanelStrategy
from research.general.parameter_refinement import RefinementSpec, AxisRefinement
from research.general.panel_data import TradeableMinuteParquetPanel, ContractDelisting
from strategies.btc_residual import ResidualStudy, ResidualPerpetualLedger
from research.general.pipeline import ContinuousPanelSleeves
from research.general.perpetual_sleeves import PerpetualSettings
from dataclasses import replace, asdict

ROOT="~/crypto_raw/um_klines_1m"
# Historical public notices for the contracts implicated by the development
# coverage audit. Dates are UTC; use the notice only from its publication.
_NOTICE="https://www.binance.com/en/support/announcement/detail/"
DELISTINGS=tuple(ContractDelisting(symbol,announced,settlement,_NOTICE+article) for symbol,announced,settlement,article in (
    ("LENDUSDT","2020-10-03T10:59:00Z","2020-10-10T00:00:00Z","17595222999545348c8acdd5dc41c00a"),
    ("LUNAUSDT","2022-05-12T14:59:00Z","2022-05-12T15:30:00Z","ef3ce76d5c2d45ee9b6dc3f281cde744"),
    ("FTTUSDT","2022-11-13T09:47:00Z","2022-11-14T04:00:00Z","3b4c7c08479b48d48189191e37a7adca"),
    ("MATICUSDT","2024-08-28T09:00:00Z","2024-09-04T09:00:00Z","6a6de383727f4659a3050f7982e1620f"),
    ("ALPACAUSDT","2025-04-24T04:00:00Z","2025-04-30T09:00:00Z","0274f9d47da1437990bc13eb17b0ec99"),
    ("WAVESUSDT","2024-06-03T03:00:00Z","2024-06-11T09:00:00Z","f65faeeefe07417a8b6dd2900ba8da7e"),
    ("FTMUSDT","2024-12-24T07:00:00Z","2025-01-06T09:00:00Z","aec6fcbc84b749eeab6690e6bcac2f3d"),
))
# Experiment parameters live here; the strategy implements the rules.
STUDY=ResidualStudy(
    representations=("5min","15min","30min","1h","4h","1d"),
    base_frequency="5min",
    lookback_bars=(3,8,16,32),
    z_thresholds=(1.,1.5,2.,2.5),
    beta_days=30,
    z_days=30,
    universe_size=30,
    universe_days=30,
    universe_frequency="1h",
    min_history_fraction=.85,
    benchmark="BTCUSDT",
    delistings=DELISTINGS,
)
LOADER=TradeableMinuteParquetPanel(ROOT,"2020-01-01T00:00:00Z",
                         "~/.cache/financial_research_engine",
                         frequency=STUDY.base_frequency,screen=STUDY.screen,delistings=STUDY.delistings)
_BASE=dict(
    data=ROOT,
    cutoff="2025-07-03T00:00:00Z",
    instrument_kind="futures",
    strategy=PanelStrategy(STUDY,RefinementSpec({
        "lookback_bars":AxisRefinement(integer=True),
        "z_threshold":AxisRefinement(),
    }),LOADER,identity=dict(
        **asdict(STUDY),
        sampling="all synchronized complete UTC candles; first entry while flat",
        holding_policy="hold intended long/short until residual crosses zero; exit on universe removal or published delisting notice",
        price_policy="positive-volume native bars only; no prices at/after verified settlement; original prior-volume screen unchanged",
        target="fixed lagged beta, simple price returns, unit gross pair notional",
        loader_start=str(LOADER.start),
    )),
    protocol=ResearchProtocol(
        horizons=(),
        holding_time_horizons=True,
        # A 30-day beta, 30-day score normalizer and rolling residual
        # can induce persistence; this is the minimum block length.
        block_days=84,
        contrasts=("directional","bullish_vs_zero","bearish_vs_zero"),
        required_contrasts=("bullish_vs_zero",),
        joint_refinement_contrasts=("bullish_vs_zero","bearish_vs_zero"),
    ),
    output_dir="results/btc_residual_multires",
)


SETTINGS=PerpetualSettings("~/crypto_raw/um_funding",fee_bps=5.,slippage_bps=5.,maintenance_fraction=.10,
                          allow_missing_funding_price_proxy=True)
def track(name,direction):
    base=dict(_BASE)
    contrast=f"{name}_vs_zero"
    base["protocol"]=replace(base["protocol"],required_contrasts=(contrast,))
    base["strategy"]=replace(base["strategy"],identity={**base["strategy"].identity,"side":name})
    base["execution"]=ContinuousPanelSleeves(
        ResidualPerpetualLedger(STUDY,SETTINGS,direction),
        dict(**asdict(SETTINGS),side=name,benchmark=STUDY.benchmark,
             entry=f"next {STUDY.base_frequency} close proxy; no delayed entry after missing fill",
             exit=f"residual normalizes, universe removal or public delisting notice, retry missing exits; flat at last {STUDY.base_frequency} close strictly before fold boundary",
             sizing=f"unit initial equity; gross pair budget equity / {STUDY.universe_size}; positive lagged beta at entry; no BTC netting",
             capital="fixed allocations per fold, no daily rebalancing",
             funding=f"actual historical rates, next {STUDY.base_frequency} close proxy, charge pre-trade holdings; no new entry before first observed funding; subsequent missing coverage blocks; if a held leg lacks a traded close, use its latest known close for funding valuation only; report count, symbols, stale age and approximate payment magnitude",
             liquidation=f"provisional {SETTINGS.maintenance_fraction:.0%} gross maintenance threshold checked at {STUDY.base_frequency} close only; no live margin model",
             data_limits="no historical bid/ask or intrabar executable fills; stale marks only for held positions, never fills"),
    )
    base["output_dir"]=f"results/btc_residual_multires/{name}"
    return base

CONFIGS={name:track(name,direction) for name,direction in (("bullish",1),("bearish",-1))}
