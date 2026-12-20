"""Run correlation filtering and chronological volatility forecast validation."""
import argparse
from pathlib import Path
from research.hawkes_validation import run_validation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-folder",default=None)
    parser.add_argument("--data",default=None,help="Override original training data location")
    args = parser.parse_args()
    if args.run_folder is None:
        runs = sorted(p for p in Path("results").glob("hawkes_volatility_*")
                      if (p/"summary.json").is_file() and (p/"predictors.csv").is_file()
                      and (p/"targets.csv").is_file())
        if not runs:
            parser.error("No completed Hawkes results found; specify --run-folder.")
        args.run_folder = runs[-1]
    run_validation(args.run_folder,source=args.data)
