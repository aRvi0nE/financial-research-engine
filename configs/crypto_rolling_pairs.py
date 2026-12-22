"""Rolling pair persistence diagnostic (not a trading strategy)."""
from configs.crypto_pair_discovery import PAIR_SCREEN as _PAIR_SCREEN
from rolling_pair_discovery import RollingPairSpec

ROLLING_PAIR_SCREEN=dict(
    data=_PAIR_SCREEN["data"],loader=_PAIR_SCREEN["loader"],cutoff=_PAIR_SCREEN["cutoff"],
    spec=RollingPairSpec(frequency="4h",lookback_days=(90,180),forward_days=(30,90),step_days=30,
                         min_contiguous_fraction=.85,min_correlation=.60,adf_lags=6,alpha=.05),
    output_dir="results/crypto_rolling_pairs",
)
