"""Change only DATA and STRATEGY to investigate a new strategy/asset."""
import argparse
from dataclasses import replace
from research.general import run_engine, ExecutionSpec
from strategies.definitions import donchian_spec

DATA = "results/20261218T013640_689659Z"
STRATEGY = donchian_spec()
EXECUTION = ExecutionSpec()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DATA)
    parser.add_argument("--strategy",choices=["configured","degrading"],default="configured",
                        help="Use the configured strategy, or the matched-window degrading Donchian.")
    parser.add_argument("--stage",choices=["development","holdout"],default="development")
    parser.add_argument("--position",choices=["long_cash","long_short"],default=EXECUTION.position)
    parser.add_argument("--cost-per-side",type=float,default=EXECUTION.cost_per_side)
    parser.add_argument("--position-threshold",type=float,default=EXECUTION.position_threshold)
    parser.add_argument("--short-borrow-apr",type=float,default=EXECUTION.short_borrow_apr)
    parser.add_argument("--maintenance-margin",type=float,default=EXECUTION.maintenance_margin)
    parser.add_argument("--cutoff",default=None)
    parser.add_argument("--timestamp-unit",choices=["s","ms","us","ns"])
    parser.add_argument("--reuse-legacy",action="store_true")
    args=parser.parse_args()
    execution=replace(EXECUTION,position=args.position,cost_per_side=args.cost_per_side,
        position_threshold=args.position_threshold,short_borrow_apr=args.short_borrow_apr,
        maintenance_margin=args.maintenance_margin)
    strategy=STRATEGY
    if args.strategy=="degrading":
        from strategies.decaying_donchian import degrading_donchian_spec
        strategy=degrading_donchian_spec()
        if args.reuse_legacy:
            parser.error("The degrading forecast requires new research; omit --reuse-legacy.")
    run_engine(args.data,strategy,execution,stage=args.stage,cutoff=args.cutoff,
        timestamp_unit=args.timestamp_unit,reuse_legacy=args.reuse_legacy)
