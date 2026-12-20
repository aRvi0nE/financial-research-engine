"""Run the standalone volatility prediction study from the project root."""
import argparse
from pathlib import Path
from research.hawkes_study import run_study, DEFAULT_SOURCE

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_SOURCE,
                        help="Original split folder or original OHLC minute CSV")
    parser.add_argument("--cutoff", help="Original exclusive training cutoff; required for a raw CSV")
    parser.add_argument("--timestamp-unit", choices=("s","ms","us","ns"))
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--plateau-only", nargs="?", const="latest", default=None,
                        help="Use an existing Hawkes run folder (default latest completed run)")
    args = parser.parse_args()
    if args.plateau_only is not None:
        from research.hawkes_plateaus import analyse_plateaus
        if args.plateau_only == "latest":
            folders = sorted(p for p in Path(args.output_dir).glob("hawkes_volatility_*")
                             if p.is_dir() and (p/"summary.json").is_file()
                             and (p/"predictive_power.csv").is_file())
            if not folders:
                parser.error("No completed Hawkes run found. Specify its results folder.")
            folder = folders[-1]
        else:
            folder = Path(args.plateau_only)
        analyse_plateaus(folder)
    else:
        run_study(args.data, cutoff=args.cutoff,
                  timestamp_unit=args.timestamp_unit, output_dir=args.output_dir)
