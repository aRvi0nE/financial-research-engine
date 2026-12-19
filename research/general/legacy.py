"""Explicit compatibility adapter for the historical binary Donchian caches."""
from pathlib import Path
import json
import numpy as np
from . import protocol as p
from .engine import _strategy_identity,_sha


def verified_legacy(source,strategy,stage):
    from strategies.definitions import donchian_spec
    if source is None or _strategy_identity(strategy)!=_strategy_identity(donchian_spec()):
        raise ValueError("Legacy replay is only for the exact previous 76-lookback binary Donchian strategy and existing split.")
    source=Path(source)
    summary=json.loads((source/"summary.json").read_text())
    if summary["strategy"]!="donchian_signal":
        raise ValueError("Original run is not Donchian.")
    fw=source/"full_walk_forward"
    old=json.loads((fw/"method.json").read_text())
    checks={"version":"1.0","training_run":source.name,
        "parameters":list(strategy.sweeps[0].labels),"initial_years":p.INITIAL_YEARS,
        "evaluation_months":p.EVAL_MONTHS,"plateau_min_points":p.MIN_PLATEAU,
        "absolute_correlation_threshold":p.CORRELATION,"frequencies":list(strategy.frequencies),
        "horizons":list(p.HORIZONS),"bootstrap_draws":p.N_BOOT,"bootstrap_seed":p.RANDOM_STATE,
        "bootstrap_block_days":2*max(p.HORIZONS),"cost_per_side":.00105,
        "position_change_threshold":.05,"alpha":p.ALPHA,
        "no_model_rule":"force cash at first evaluation close, including sub-threshold exposure"}
    if any(old.get(k)!=v for k,v in checks.items()):
        raise ValueError("Legacy method differs from the frozen research protocol.")
    stat=(source/"train.csv").stat()
    if old["source_bytes"]!=stat.st_size or old["source_mtime_ns"]!=stat.st_mtime_ns:
        raise ValueError("Original train.csv differs from the legacy run.")
    if stage=="development":
        folder=fw
    else:
        folder=source/"holdout"
        hold=json.loads((folder/"method.json").read_text())
        stat=(source/"test.csv").stat()
        if (hold["frozen_method"]!=checks or hold["test_bytes"]!=stat.st_size
            or hold["test_mtime_ns"]!=stat.st_mtime_ns
            or hold["signal_decay"] or hold["leverage"]):
            raise ValueError("Original test data or method differs from the legacy run.")
    identity={str(f.relative_to(folder)):_sha(f)
        for f in sorted(folder.glob("fold_*/fold_summary.json"))}
    identity.update({str(f.relative_to(folder)):_sha(f)
        for f in sorted(folder.glob("fold_*/evaluation_targets.npy"))})
    if not identity:
        raise ValueError("No previous forecast caches available.")
    identity["method.json"]=_sha(folder/"method.json")
    return folder,identity


def legacy_target(folder,i,bounds,n,position,stage):
    fold=folder/f"fold_{i:02d}"
    report=json.loads((fold/"fold_summary.json").read_text())
    target=np.load(fold/"evaluation_targets.npy",allow_pickle=False)
    for k in ("fold","evaluation_start","evaluation_end"):
        if report[k]!=bounds[k]:
            raise ValueError("Legacy cache has unexpected evaluation dates.")
    if stage=="development":
        if report["training_end"]!=bounds["evaluation_start"]:
            raise ValueError("Legacy cache has unexpected training date.")
    elif (report["last_training_close"]!=bounds["last_training_close"]
        or report["training_rows"]!=bounds["training_rows"]):
        raise ValueError("Legacy holdout cache has unexpected training boundary.")
    if target.shape!=(n,) or not np.isfinite(target).all() or (target<0).any() or (target>1).any():
        raise ValueError("Invalid binary legacy target cache.")
    count=len(report["selected_signals"])
    if report["status"]=="SIGNALS_SELECTED":
        if count==0 or any(not np.isclose(s["weight"],1/count) for s in report["selected_signals"]):
            raise ValueError("Legacy cache lacks equal-weight selected forecasts.")
        if not np.allclose(target*count,np.round(target*count),atol=1e-10,rtol=0):
            raise ValueError("Legacy targets do not correspond to binary equal-weight forecasts.")
        if position=="long_short":
            target=2*target-1
    elif count or np.any(target!=0):
        raise ValueError("Legacy no-model fold must be cash.")
    return report,target
