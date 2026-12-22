"""One current strategy-agnostic research entry point. Use a Python configuration."""
import argparse
import runpy
from pathlib import Path
from research.general import run_engine

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,help="Python file declaring CONFIG dictionary")
    parser.add_argument("--data",help="Override data location only")
    parser.add_argument("--output-dir",help="Override result location only")
    parser.add_argument("--reuse-selection",help="Completed compatible selection-only results directory, or latest")
    parser.add_argument("--resume-run",help="Resume verified completed consecutive folds from this prior results directory")
    parser.add_argument("--track",help="Select one named configuration track (default: all tracks)")
    parser.add_argument("--workers",type=int,help="Bounded CPU worker count (auto: RAM-aware, up to 8; 1 = serial)")
    parser.add_argument("--no-shared-computations",action="store_true",help="Recompute identical cross-track inference for parity checks")
    parser.add_argument("--scratch-dir",default="~/.cache/financial_research_engine/scratch",help="Disk-backed temporary arrays (use a disk, not tmpfs)")
    parser.add_argument("--checkpoint-dir",default="~/.cache/financial_research_engine/research_checkpoints",help="Reuse verified completed shared selection stages across runs")
    parser.add_argument("--no-checkpoints",action="store_true",help="Disable persistent selection checkpoints")
    args=parser.parse_args()
    if args.workers is not None and args.workers<1: parser.error("--workers must be positive")
    namespace=runpy.run_path(args.config)
    if "ROLLING_PAIR_SCREEN" in namespace:
        if any(k in namespace for k in ("CONFIG", "CONFIGS", "PAIR_SCREEN")):
            parser.error("Declare one research route only.")
        if args.track or args.reuse_selection:
            parser.error("Rolling pair discovery has no fitted strategy tracks or selection reuse.")
        from rolling_pair_discovery import run_rolling_pair_discovery
        from research.general.runtime import runtime
        config=dict(namespace["ROLLING_PAIR_SCREEN"])
        if args.data: config["data"]=args.data
        if args.output_dir: config["output_dir"]=args.output_dir
        if args.resume_run: config["resume_run"]=args.resume_run
        with runtime(args.workers, share=False, scratch_dir=args.scratch_dir) as rt:
            print(f"Rolling pair workers: {rt.workers}",flush=True)
            run_rolling_pair_discovery(**config)
        return
    if "PAIR_SCREEN" in namespace:
        if "CONFIG" in namespace or "CONFIGS" in namespace:
            parser.error("Declare one research route only.")
        if args.track or args.resume_run or args.reuse_selection:
            parser.error("Pair discovery has no fitted strategy tracks, execution, or strategy checkpoints.")
        from pair_discovery import run_pair_discovery
        from research.general.runtime import runtime
        config=dict(namespace["PAIR_SCREEN"])
        if args.data: config["data"]=args.data
        if args.output_dir: config["output_dir"]=args.output_dir
        with runtime(args.workers, share=False, scratch_dir=args.scratch_dir) as rt:
            print(f"Pair discovery workers: {rt.workers}",flush=True)
            run_pair_discovery(**config)
        return
    tracks=namespace.get("CONFIGS")
    if tracks is None: tracks={"":namespace["CONFIG"]}
    if args.track:
        if args.track not in tracks: parser.error(f"Unknown track {args.track}; choices: {list(tracks)}")
        tracks={args.track:tracks[args.track]}
    if args.resume_run and len(tracks)>1:
        parser.error("--resume-run requires --track to identify the matching direction.")
    if args.resume_run and args.reuse_selection:
        parser.error("--resume-run and --reuse-selection are mutually exclusive.")
    if args.reuse_selection and len(tracks)>1:
        parser.error("Selection reuse must identify a single strategy track.")
    failed=[]
    from research.general.runtime import runtime
    with runtime(args.workers,share=not args.no_shared_computations,scratch_dir=args.scratch_dir,
                 checkpoint_dir=None if args.no_checkpoints else args.checkpoint_dir) as rt:
        print(f"Research workers: {rt.workers} | shared computations: {rt.share}",flush=True)
        for name,config in tracks.items():
            config=dict(config)
            if args.data: config["data"]=args.data
            if args.output_dir: config["output_dir"]=str(Path(args.output_dir)/name)
            if args.reuse_selection: config["reuse_selection"]=args.reuse_selection
            if args.resume_run: config["resume_run"]=args.resume_run
            if name: print(f"Strategy track: {name}",flush=True)
            try:
                run_engine(**config)
            except Exception:
                if len(tracks)==1: raise
                import traceback
                traceback.print_exc()
                failed.append(name)
    if failed:
        parser.exit(1,"Failed strategy tracks (others were still attempted): "+", ".join(failed)+"\n")

if __name__=="__main__":
    main()
