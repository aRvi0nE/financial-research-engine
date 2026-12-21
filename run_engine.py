"""One current strategy-agnostic research entry point. Use a Python configuration."""
import argparse
import runpy
from research.general import run_engine

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,help="Python file declaring CONFIG dictionary")
    parser.add_argument("--data",help="Override data location only")
    parser.add_argument("--output-dir",help="Override result location only")
    args=parser.parse_args()
    config=dict(runpy.run_path(args.config)["CONFIG"])
    if args.data: config["data"]=args.data
    if args.output_dir: config["output_dir"]=args.output_dir
    run_engine(**config)

if __name__=="__main__":
    main()
