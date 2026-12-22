"""New exploratory experiment: asset-specific BTC-hedged forecasts and portfolios."""
from dataclasses import replace,asdict
from configs.btc_residual import _BASE,STUDY,SETTINGS
from research.general.asset_portfolios import AssetPortfolioSleeves
from strategies.residual_asset_portfolio import ResidualAssetPortfolios

CONFIG=dict(_BASE)
CONFIG["strategy"]=replace(_BASE["strategy"],identity={**_BASE["strategy"].identity,
    "selection_scope":"individual historical asset; both directions independently confirmed"})
CONFIG["output_dir"]="results/btc_residual_assets"
CONFIG["execution"]=AssetPortfolioSleeves(ResidualAssetPortfolios(STUDY,SETTINGS),dict(
    **asdict(SETTINGS),benchmark=STUDY.benchmark,
    significance="per-asset joint maxT; Bonferroni across discovery-roster assets",
    forecast="sum(nonnegative normalized signal weights * signed actually activated state)",
    sizing="absolute combined forecast times post-cost asset portfolio equity; entry-lagged aligned-signal weighted beta; resize only on target change",
    signal_weight_fit="existing net standalone signal sleeve training objective; exact combined target ledger replay",
    asset_weight_fit="existing net combined asset portfolio return training objective; fixed allocations at outer fold boundary",
    allocation="each asset portfolio independently funded; both legs netted within asset, no BTC netting across assets",
    weight_policy="paired prior OOS gate for joint hierarchical trained policy versus all-equal policy",
    eligibility="preserved original all-symbol causal daily universe membership; discovery roster frozen per fold",
    funding="existing actual funding and missing mark policy; flat before phase boundary",
    limits="dimensionless, unit gross pair budget, same provisional fees and slippage, no executable quote guarantees"
))
