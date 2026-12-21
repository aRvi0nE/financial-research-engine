"""Existing BTC session strategy with fixed stops. Real session constraints are explicit."""
from research.general import ResearchProtocol, SessionStrategy
from research.general.barrier_execution import BarrierSettings
from strategies.intraday_trend import study_spec
from strategies.intraday_trend_nasdaq import refinement_spec
from strategies.intraday_trend_execution import spot_sleeve_execution
study=study_spec()
CONFIG=dict(
    data="results/20261218T013640_689659Z",
    instrument_kind="spot",
    strategy=SessionStrategy(study,refinement_spec()),
    protocol=ResearchProtocol(horizons=study.return_windows,block_days=study.block_days),
    execution=spot_sleeve_execution(study,BarrierSettings(),"fixed_stop"),
)
