"""Historical BTC directional signal with the existing fractional spot cost model."""
from research.general import ResearchProtocol, ExecutionSpec
from strategies.definitions import donchian_spec

CONFIG=dict(
    data="results/20261218T013640_689659Z",
    instrument_kind="spot",
    strategy=donchian_spec(),
    protocol=ResearchProtocol(horizons=("1d","7d","30d","90d")),
    execution=ExecutionSpec(),
)
