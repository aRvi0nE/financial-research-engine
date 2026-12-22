"""Current public, development-only reference engine.

Historical pipelines are preserved in Git history. New research uses this orchestrator. Each outer prefix repeats the same
mandatory selection gate and only confirmed representatives reach execution.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import tempfile
from time import perf_counter
import numpy as np
import pandas as pd
from research.data import load_data
from research.market_clock import sequence_index, ORIGIN
from .config import ResearchClock, ResearchProtocol
from .spec import ExecutionSpec, StrategySpec
from .selection_pipeline import make_adapter, select_fit, SessionStrategy, PanelStrategy
from .ledger_checkpoints import write_json
from .execution import simulate, daily_equity, sharpe
from .weighting import _fit, _target, _calibration_execution, WINDOW_DAYS
from .weight_validation import compare_sharpes
from .sleeve_weights import fit_weights, static_returns

VERSION="3.0-refined-development"

def load_development(source,cutoff,timestamp_unit=None):
    """Fixed split; never open test.csv, never recompute the boundary."""
    meta=None
    if isinstance(source,(str,Path)):
        source=Path(source).expanduser()
    if isinstance(source,Path) and source.is_dir():
        meta=json.loads((source/"summary.json").read_text())["training"]
        boundary=pd.to_datetime(meta["exclusive_cutoff"],utc=True)
        if cutoff is not None and pd.to_datetime(cutoff,utc=True)!=boundary:
            raise ValueError("Existing exclusive cutoff cannot change.")
        source=source/"train.csv"
    else:
        if cutoff is None: raise ValueError("Raw data require an explicit immutable exclusive cutoff.")
        boundary=pd.to_datetime(cutoff,utc=True)
    if pd.isna(boundary): raise ValueError("Invalid cutoff.")
    chunks=[source.copy()] if isinstance(source,pd.DataFrame) else pd.read_csv(source,chunksize=250_000)
    frames=[]; prev=None
    for raw in chunks:
        if "timestamp" in raw:
            if pd.api.types.is_numeric_dtype(raw.timestamp) and timestamp_unit is None:
                raise ValueError("Numeric timestamp: declare timestamp_unit.")
            t=pd.to_datetime(raw.timestamp,utc=True,unit=timestamp_unit,errors="raise")
        elif "open_time_us" in raw:
            t=pd.to_datetime(raw.open_time_us,unit="us",utc=True)+pd.Timedelta("1min")
        else: raise ValueError("Need native completed UTC timestamps.")
        if t.isna().any() or t.duplicated().any() or not t.is_monotonic_increasing or (prev is not None and len(t) and t.iloc[0]<=prev):
            raise ValueError("Input must be chronological, with unique valid timestamps.")
        if len(t): prev=t.iloc[-1]
        before=t<boundary
        if meta is not None and not before.all(): raise ValueError("Saved training partition contains holdout rows.")
        kept=raw.loc[before].copy(); kept["timestamp"]=t[before]
        if len(kept): frames.append(kept)
        if not before.all(): break
    if hasattr(chunks,"close"): chunks.close()
    if not frames: raise ValueError("No development observations.")
    raw=pd.concat(frames,ignore_index=True)
    f=load_data(raw)
    if meta is not None:
        if len(f)!=meta["rows"] or f.timestamp.iloc[0]!=pd.Timestamp(meta["start"]) or f.timestamp.iloc[-1]!=pd.Timestamp(meta["end"]):
            raise ValueError("Recorded training partition differs.")
    f=f.set_index("timestamp")
    f.index=f.index.as_unit("ns")
    v=f.close.to_numpy(float)
    if len(f)<2 or not np.isfinite(v).all() or (v<=0).any():
        raise ValueError("Invalid development closes.")
    return f,boundary

def schedule(clock_index,protocol):
    origin=ORIGIN if protocol.clock.market else clock_index[0].ceil("D")
    end=clock_index[-1].floor("D")
    if protocol.initial_days is None:
        first=origin+pd.DateOffset(years=4)
        boundary=lambda n:first+pd.DateOffset(months=n*6)
    else:
        first=origin+pd.Timedelta(days=protocol.initial_days)
        boundary=lambda n:first+pd.Timedelta(days=n*protocol.evaluation_days)
    folds=[]; i=0
    while boundary(i+1)<=end:
        l,r=boundary(i),boundary(i+1)
        a,b=clock_index.searchsorted([l,r],side="right")
        if a<2 or b-a<2: raise ValueError("Fold has insufficient native observations.")
        folds.append((l,r,int(a),int(b))); i+=1
    return folds

def _real_day_ends(clock,real,expected):
    pos=clock.searchsorted(expected,side="right")-1
    return pd.DatetimeIndex(pd.Series(real).reindex(pos).array,name="last_observed_utc")

def _equity_frame(clock,real,eq,bh,first,end):
    daily,missing=daily_equity(clock,eq,bh,first,end)
    daily.index.name="research_day_end"
    daily.insert(0,"last_observed_utc",_real_day_ends(clock,real,daily.index))
    return daily

def _jsonable(o):
    if isinstance(o,np.generic): return o.item()
    return o

class SpotPortfolio:
    """Historical fractional notional close execution; never used for futures."""
    def __init__(self,execution):
        self.spec=execution
        self.calibration=_calibration_execution(execution)

    def manifest(self): return {"model":"fractional_spot",**asdict(self.spec)}

    def prepare_fold(self,adapter,fit,training,evaluation,real_history,protocol,out,exe):
        reps=fit.representatives; n=len(reps)
        if not n:
            return np.zeros(len(evaluation)),np.zeros(len(evaluation)),dict(status="NO_SIGNALS",weights=[])
        # Fit scores using ONLY training prefix and verify confirmation reconstruction.
        ix=training.index
        score=adapter.scores(training,fit,ix)
        valid=np.isfinite(score).all(axis=1)
        equal=np.full(n,1/n)
        w=equal; report=dict(status="FEWER_THAN_TWO_SIGNALS",weights=w.tolist())
        if n>=2:
            if valid.any():
                start=ix[np.flatnonzero(valid)[0]].ceil("D")
                end=ix[-1].floor("D")
                nd=int((end-start)/pd.Timedelta("1d"))
                mask=(ix>start)&(ix<=end)
                if nd>=WINDOW_DAYS and mask.sum()>=2 and valid[mask].all():
                    prepared=(ix[mask],training.close.to_numpy(float)[mask],score[mask].copy(),start,nd)
                    w,report=_fit(reps,out/"weight_fit",self.calibration,exe,
                                    prepared_override=prepared,real_times=real_history[:len(training)][mask],
                                    annualization=protocol.clock.days_per_year)
                else: report=dict(status="INSUFFICIENT_COMPLETE_TRAINING_DAYS",weights=w.tolist())
            else: report=dict(status="INSUFFICIENT_COMPLETE_TRAINING_DAYS",weights=w.tolist())
        # Only after weights have been determined may evaluation forecasts be built.
        history=pd.concat([training,evaluation])
        scores=adapter.scores(history,fit,evaluation.index)
        if not np.isfinite(scores).all(): raise RuntimeError("Unavailable evaluation forecast.")
        return _target(scores,self.spec.position,equal),_target(scores,self.spec.position,w),report

    def replay(self,clock,real,data,targets,force,first,end,protocol,*,shadow,liquidate_end):
        policy=self.calibration if shadow else self.spec
        eq,bh,details=simulate(real,data.close,targets,force,policy,liquidate_end=liquidate_end)
        return _equity_frame(clock,real,eq,bh,first,end),details

@dataclass(frozen=True)
class SessionSleeves:
    """A strategy-owned, net daily-return provider for independently traded sleeves.

    Callable receives only the given data prefix and frozen selection fit. Must return a DataFrame indexed by research day ends, in
    representative order, containing net daily simple returns. It must
    model the actual instrument/entry/exit/costs, not forecast returns.
    """
    ledger: object
    identity: dict

    def __post_init__(self):
        if not callable(self.ledger) or not self.identity: raise ValueError("Explicit sleeve execution model required.")

    def manifest(self): return {"model":"session_sleeves",**self.identity}

    def prepare_fold(self,adapter,fit,training,evaluation,real_history,protocol,out,exe):
        n=len(fit.representatives)
        if not n:
            # Outer orchestrator provides exact expected evaluation day count.
            return None,None,dict(status="NO_SIGNALS",weights=[])
        train=self.ledger(training,fit)
        if train.shape[1]!=n or not train.index.is_monotonic_increasing or train.index.has_duplicates:
            raise ValueError("Invalid sleeve ledger.")
        if len(train) and train.index[-1]>training.index[-1]: raise ValueError("Future training ledger.")
        w,report=fit_weights(train,out/"weight_fit",annualization=protocol.clock.days_per_year)
        e=self.ledger(pd.concat([training,evaluation]),fit)
        pd.testing.assert_frame_equal(train,e.reindex(train.index),check_freq=False)
        return e.mean(axis=1),e@w,report


class ExecutionBlocked(ValueError):
    """Not a failed strategy: required observable execution data are unavailable."""

@dataclass(frozen=True)
class ContinuousPanelSleeves:
    """Independent, continuously held multi-leg sleeves, capital split at fold start.

    Unlike flat-at-close sleeves, allocations drift with equity until the next
    fold. The ledger must start flat, charge all open/close costs and liquidate
    at the boundary, returning actual net daily modeled P&L, not target labels.
    """
    ledger: object
    identity: dict

    def __post_init__(self):
        if not callable(self.ledger) or not self.identity:
            raise ValueError("Explicit multi-leg execution model required.")

    def manifest(self): return {"model":"continuous_panel_sleeves",**self.identity}

    def prepare_fold(self,adapter,fit,training,evaluation,real_history,protocol,out,exe,*,history=None):
        n=len(fit.representatives)
        if not n:
            return None,None,dict(status="NO_SIGNALS",weights=[])
        if protocol.clock.market: raise ValueError("Panel requires UTC clock.")
        start=training.index[0].ceil("D")
        boundary=training.index[-1].floor("D")
        end=evaluation.index[-1].floor("D")
        # Each ledger starts flat and closes at its own boundary. Never train
        # on equity generated by the evaluation portion of the source.
        print(f"    Training execution: {n} representatives",flush=True)
        train=self.ledger(training,fit,start,boundary,out/"training_execution")
        def checked(frame,a,b):
            expected=pd.date_range(a+pd.Timedelta(days=1),b,freq="D")
            if frame.shape!=(len(expected),n) or not frame.index.equals(expected):
                raise ExecutionBlocked("Incomplete or misaligned continuous sleeve ledger.")
            if not np.isfinite(frame.to_numpy()).all() or (frame.to_numpy()<-1).any():
                raise ExecutionBlocked("Invalid sleeve returns.")
            return frame
        train=checked(train,start,boundary)
        print("    Training weights on net sleeve returns",flush=True)
        w,report=fit_weights(train,out/"weight_fit",annualization=protocol.clock.days_per_year,static=True)
        if history is None: history=pd.concat([training,evaluation])
        print(f"    Evaluation execution: {n} representatives",flush=True)
        ev=checked(self.ledger(history,fit,boundary,end,out/"evaluation_execution"),boundary,end)
        # Evaluation accounts are independently funded once at fold start.
        return (pd.Series(static_returns(ev,np.full(n,1/n)),index=ev.index),
                pd.Series(static_returns(ev,w),index=ev.index),report)

def _scope_identity(source):
    # No reusable forecast caches in v3. Every new run is independent.
    files={}
    root=Path(__file__).resolve().parents[2]
    for folder in ("research","strategies"):
        for path in sorted((root/folder).rglob("*")):
            if path.suffix in (".py",".cpp"):
                files[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return files

def _selection_checkpoint_code(code):
    """Precisely scoped execution-only transition; all other source hashes bind.

    Never disregard arbitrary code edits. The checked-in compatibility record
    lists exact old/new hashes for the three reviewed modified modules. If a
    later edit changes any of them, this transition no longer applies.
    """
    from .fold_resume import same_code
    code,optimized=same_code(code)
    path=Path(__file__).resolve().parents[2]/"configs"/"funding_proxy_checkpoint_compat.json"
    if not path.is_file():
        return code,optimized
    record=json.loads(path.read_text())
    changed=record["changed"]
    expected={"research/general/pipeline.py","research/general/perpetual_sleeves.py","strategies/btc_residual.py"}
    if set(changed)!=expected or record.get("revision")!="funding_missing_candle_proxy_v1":
        raise ValueError("Invalid audited selection compatibility record.")
    if not all(code.get(name)==pair["new"] for name,pair in changed.items()):
        return code,optimized
    return {**code,**{name:pair["old"] for name,pair in changed.items()}},True


def run_engine(data,strategy,execution=None,*,protocol:ResearchProtocol|None=None,
               stage="development",output_dir="results",cutoff=None,timestamp_unit=None,
               instrument_kind=None,reuse_legacy=False,weight_training=True,reuse_selection=None,resume_run=None):
    """One current orchestration path, no auto-holdout or coarse fallbacks.

    Explicit futures execution adapters must implement the same portfolio
    interface; passing spot-style ExecutionSpec with futures is prohibited.
    Without execution, selection runs but reports blocked execution for survivors.
    """
    if reuse_legacy or not weight_training:
        raise ValueError("Current engine cannot bypass required stages; historical reproduction requires the previous Git revision.")
    if stage!="development":
        raise ValueError("Holdout is sealed for current methodology until explicit frozen-policy validation is implemented.")
    if protocol is None:
        raise ValueError("Supply the declared ResearchProtocol, including forecast horizons.")
    if instrument_kind not in ("spot","futures","other"):
        raise ValueError("Declare instrument_kind; do not infer execution from a CSV filename.")
    if isinstance(execution,ExecutionSpec):
        if instrument_kind!="spot": raise ValueError("Fractional spot execution is not a futures model.")
        execution=SpotPortfolio(execution)
    if instrument_kind=="futures" and execution is not None:
        from .futures_execution import FuturesPortfolio
        if not isinstance(execution,FuturesPortfolio) and not (isinstance(strategy,PanelStrategy) and isinstance(execution,ContinuousPanelSleeves)):
            raise ValueError("Futures require the declared raw-contract or continuous perpetual-panel execution adapter.")
    if execution is not None and not all(callable(getattr(execution,n,None)) for n in ("manifest","prepare_fold")):
        raise ValueError("Execution adapter contract missing.")
    asset_selection=callable(getattr(execution,"select_fold",None))
    if asset_selection and (not isinstance(strategy,PanelStrategy) or not isinstance(execution,ContinuousPanelSleeves)):
        raise ValueError("Asset selection requires continuous panel execution.")
    if asset_selection and (resume_run is not None or reuse_selection is not None):
        raise ValueError("Asset portfolio runs use separate selection checkpoints; pooled fold/selection recovery is incompatible.")
    if resume_run is not None and (reuse_selection is not None or not isinstance(execution,ContinuousPanelSleeves)):
        raise ValueError("Completed-fold resumption currently requires continuous panel execution, without --reuse-selection.")
    run_started=perf_counter()
    if isinstance(strategy,PanelStrategy):
        if cutoff is None: raise ValueError("Panel requires a fixed exclusive holdout cutoff.")
        boundary=pd.to_datetime(cutoff,utc=True)
        actual=strategy.loader.load(data,boundary)
        if (not isinstance(actual,pd.DataFrame) or not isinstance(actual.index,pd.DatetimeIndex) or
            not len(actual) or actual.index.tz is None or actual.index.has_duplicates or
            not actual.index.is_monotonic_increasing or actual.index[-1]>=boundary):
            raise ValueError("Invalid development panel or holdout exposure.")
    else:
        actual,boundary=load_development(data,cutoff,timestamp_unit)
    real=actual.index
    if execution is not None and callable(getattr(execution,"bind",None)):
        execution.bind(actual,real,boundary)
    research=actual.copy(deep=False) if isinstance(strategy,PanelStrategy) else actual.copy()
    if protocol.clock.market: research.index=sequence_index(len(research),protocol.clock.observations_per_day)
    research.index.name="timestamp"
    adapter=make_adapter(strategy,protocol)
    if isinstance(execution,(SessionSleeves,ContinuousPanelSleeves)) != adapter.sparse and execution is not None:
        raise ValueError("Execution architecture must match persistent vs session observation adapter.")
    if isinstance(execution,ContinuousPanelSleeves) and not isinstance(strategy,PanelStrategy):
        raise ValueError("Continuous multi-leg sleeves require a synchronized panel.")
    folds=schedule(research.index,protocol)
    out=Path(output_dir)/("engine_v3_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    if isinstance(strategy,PanelStrategy):
        from .resource_arrays import panel_digest
        print("Hashing development panel in bounded chunks",flush=True)
        identity=panel_digest(actual)
    else:
        identity=hashlib.sha256(pd.util.hash_pandas_object(actual,index=True).to_numpy().tobytes()).hexdigest()
    from .provenance import _strategy_identity
    strat_id=_strategy_identity(strategy) if isinstance(strategy,StrategySpec) else dict(name=strategy.name,
        version=strategy.version,axes=strategy.study.axes,refinement=asdict(strategy.refinement))
    if isinstance(strategy,PanelStrategy): strat_id["panel"]=strategy.identity
    # Explicit interpolation metadata.
    if isinstance(strategy,StrategySpec):
        strat_id["interpolation"]=[dict(name=s.name,scale=s.refinement_scale,integer=s.refinement_integer)
                                    for s in strategy.sweeps]
    manifest=dict(version=VERSION,data_hash=identity,exclusive_cutoff=str(boundary),
        development_start=str(real[0]),development_end=str(real[-1]),rows=len(actual),instrument_kind=instrument_kind,
        protocol=asdict(protocol),strategy=strat_id,execution=None if execution is None else execution.manifest(),
        code=_scope_identity(data),holdout_evaluated=False)
    from .runtime import current
    rt=current()
    shared_scope=None
    if rt is not None:
        manifest["runtime"]=dict(workers=rt.workers,shared_computations=rt.share)
        fn=getattr(strategy.study,"shared_selection_identity",None) if isinstance(strategy,PanelStrategy) else None
        if rt.share and reuse_selection is None and protocol.joint_refinement_contrasts and callable(fn):
            provider=fn()
            if provider is not None:
                # The provider explicitly promises side-independent observations.
                # Match data content, schema, complete protocol except the gate,
                # provider identity, refinement and boundaries, not filenames.
                spec=asdict(protocol); spec.pop("required_contrasts")
                checkpoint_code,compatible=(manifest["code"],False) if asset_selection else _selection_checkpoint_code(manifest["code"])
                if compatible:
                    manifest["selection_checkpoint_compatibility"]="audited execution-only transition; identical selection"
                shared_scope=hashlib.sha256(json.dumps(dict(data_hash=identity,
                    columns=list(actual.columns),dtypes=list(map(str,actual.dtypes)),
                    cutoff=str(boundary),provider=provider,
                    study_type=type(strategy.study).__module__+"."+type(strategy.study).__qualname__,
                    identity={k:v for k,v in strategy.identity.items() if k!="side"},
                    strategy_version=strategy.version,refinement=asdict(strategy.refinement),
                    protocol=spec,code=checkpoint_code),default=str,sort_keys=True).encode()).hexdigest()
    reuse_path=None
    if reuse_selection is not None:
        if execution is None: raise ValueError("Selection reuse is only for execution of a completed selection run.")
        from .selection_reuse import validate_run
        if str(reuse_selection)=="latest":
            candidates=sorted(Path(output_dir).glob("engine_v3_*"),reverse=True)
            errors=[]
            for candidate in candidates:
                if not (candidate/"summary.json").is_file(): continue
                try:
                    reuse_path,source_hash=validate_run(candidate,manifest,folds,real)
                    break
                except (ValueError,KeyError,OSError) as exc:
                    errors.append(f"{candidate.name}: {exc}")
            if reuse_path is None:
                raise ValueError("No compatible completed selection-only run found; no silent rebuild. "+
                                 "; ".join(errors[:3]))
        else:
            reuse_path,source_hash=validate_run(reuse_selection,manifest,folds,real)
        manifest["selection_source"]={"path":str(reuse_path),"manifest_sha256":source_hash}
        print(f"Verified completed selection run: {reuse_path}",flush=True)
    source=None; same=False
    if resume_run is not None:
        from . import fold_resume as recovery
        source,same=recovery.validate_source(resume_run,manifest)
        manifest["resume_source"]=dict(path=str(source),manifest_sha256=recovery.content_hash(source/"manifest.json"),
                                       exact_code=same,legacy_funding_archive_assumed_unchanged=False,
                                       recovered_folds={})
        print(f"Verified resume source: {source}; original artifacts remain untouched",flush=True)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"manifest.json",manifest)
    reports=[]; E=[]; T=[]; C=[]; F=[]; had_fit=False
    previous_e=None; previous_t=None; blocked=False; recovering_prefix=source is not None
    with tempfile.TemporaryDirectory(prefix="engine_v3_weights_") as tmp:
        exe=Path(tmp)/"search"
        for i,(l,r,a,b) in enumerate(folds,1):
            print(f"Fold {i}/{len(folds)}: training through {real[a-1]}, evaluation through {real[b-1]}",flush=True)
            folder=out/f"fold_{i:02d}"
            fold_started=perf_counter()
            if recovering_prefix:
                saved=source/f"fold_{i:02d}"
                decision=compare_sharpes(np.array([]) if previous_e is None else previous_e,
                                         np.array([]) if previous_t is None else previous_t,
                                         had_fit,annualization=protocol.clock.days_per_year)
                recovered=recovery.completed(saved,i,l,r,a,b,real,research.index[0].ceil("D"),decision,execution) if (saved/"fold_summary.json").is_file() else None
                if recovered is not None:
                    report,returns=recovered
                    if report["execution_status"]=="EVALUATED" and any(not (saved/phase/"phase_identity.json").exists()
                            for phase in ("training_execution","evaluation_execution")):
                        manifest["resume_source"]["legacy_funding_archive_assumed_unchanged"]=True
                    manifest["resume_source"]["recovered_folds"][str(i)]=recovery.copy_completed(saved,folder)
                    write_json(out/"manifest.json",manifest)
                    reports.append(report)
                    E.extend(returns["equal"]);T.extend(returns["trained"]);C.extend(returns["strategy"])
                    previous_e=np.cumprod(1+np.asarray(E));previous_t=np.cumprod(1+np.asarray(T))
                    had_fit |= report["weight_fit"]["status"]=="TRAINED"
                    print(f"  Recovered completed fold {i}; no selection or replay repeated",flush=True)
                    continue
                # A gap changes later causal policy state. Recompute this and
                # all later folds; copy only matching partial native sidecars.
                recovering_prefix=False
                if same: recovery.copy_incomplete(saved,folder)
            if asset_selection:
                folder.mkdir(parents=True,exist_ok=True)
                fit=execution.select_fold(research.iloc[:a],adapter,protocol,folder,
                                          shared_key=None if shared_scope is None else (shared_scope,a))
            else:
                fit=select_fit(research.iloc[:a],adapter,protocol,folder,saved=None if reuse_path is None else reuse_path/f"fold_{i:02d}",
                               shared_key=None if shared_scope is None else (shared_scope,a),
                               grouping_source=None if source is None else source/f"fold_{i:02d}")
            if rt is not None: rt.release_processes()
            execution_started=perf_counter()
            report=dict(fold=i,fit_real_end=str(real[a-1]),evaluation_real_start=str(real[a]),
                        evaluation_real_end=str(real[b-1]),**fit.summary)
            for key in ("discovery_exclusive_end","confirmation_start"):
                if key not in report: continue  # asset-specific confirmation boundaries are reported per asset
                j=research.index[:a].searchsorted(pd.Timestamp(report[key]),side="left")
                report[key+"_first_utc"]=str(real[j]) if j<a else None
            decision=compare_sharpes(np.array([]) if previous_e is None or blocked else previous_e,
                                     np.array([]) if previous_t is None or blocked else previous_t,
                                     had_fit and not blocked,annualization=protocol.clock.days_per_year)
            if blocked:
                report["weight_policy_reason"]="Prior OOS sequence incomplete; equal baseline."
            policy="trained" if decision["significant_improvement"] else "equal"
            report.update(weight_policy=policy,prior_oos_validation=decision)
            if execution is None:
                report.update(execution_status="BLOCKED_EXECUTION_CONFIGURATION" if fit.representatives else "NO_ELIGIBLE_SIGNALS")
            else:
                try:
                    print(f"  {fit.status}: {len(fit.representatives)} representatives; preparing execution",flush=True)
                    # The multi-leg ledger may reuse the already-sliced exact
                    # prefix instead of copying the entire native panel.
                    kwargs={"history":research.iloc[:b]} if isinstance(execution,ContinuousPanelSleeves) else {}
                    e,t,wr=execution.prepare_fold(adapter,fit,research.iloc[:a],research.iloc[a:b],real[:b],
                                                    protocol,folder,exe,**kwargs)
                except ExecutionBlocked as exc:
                    blocked=True
                    report.update(execution_status="BLOCKED_EXECUTION_DATA",execution_reason=str(exc),
                                  execution_and_policy_seconds=perf_counter()-execution_started,
                                  fold_seconds=perf_counter()-fold_started)
                    write_json(folder/"fold_summary.json",report); reports.append(report)
                    print(f"  {fit.status}: BLOCKED_EXECUTION_DATA: {exc}",flush=True)
                    del fit
                    continue
                if wr["status"]!="TRAINED":
                    policy="equal"; report["weight_policy"]=policy
                report["weight_fit"]=wr
                report["execution_status"]="EVALUATED" if fit.representatives else "CASH"
                had_fit |= wr["status"]=="TRAINED"
                if isinstance(execution,(SessionSleeves,ContinuousPanelSleeves)):
                    days=pd.date_range(l+pd.Timedelta(days=1),r,freq="D")
                    e=pd.Series(0.,index=days) if e is None else e.reindex(days)
                    t=pd.Series(0.,index=days) if t is None else t.reindex(days)
                    if not np.isfinite(e).all() or not np.isfinite(t).all() or (e<-1).any() or (t<-1).any(): raise ValueError("Invalid or incomplete session execution ledger.")
                    if isinstance(execution,ContinuousPanelSleeves):
                        tmp_daily=folder/"evaluation_daily_returns.tmp"
                        pd.DataFrame(dict(equal=e,trained=t,strategy=t if policy=="trained" else e)).to_csv(tmp_daily)
                        tmp_daily.replace(folder/"evaluation_daily_returns.csv")
                    if not blocked:
                        E.extend(e); T.extend(t); C.extend(t if policy=="trained" else e)
                        previous_e=np.cumprod(1+np.asarray(E)); previous_t=np.cumprod(1+np.asarray(T))
                else:
                    if e.shape!=(b-a,) or t.shape!=(b-a,): raise RuntimeError("Execution targets misaligned.")
                    E.append(e); T.append(t); C.append(t if policy=="trained" else e)
                    force=np.zeros(b-a,dtype=bool); force[0]=not fit.representatives; F.append(force)
                    first=folds[0][0]; s=folds[0][2]
                    def shadow(chunks):
                        v,_=execution.replay(research.index[s:b],real[s:b],research.iloc[s:b],
                             np.concatenate(chunks),np.concatenate(F),first,r,protocol,shadow=True,liquidate_end=False)
                        return v.strategy.to_numpy()
                    # Shadow prefixes are complete previous OOS observations, with no synthetic end trade.
                    previous_e=shadow(E); previous_t=shadow(T)
            report["execution_and_policy_seconds"]=perf_counter()-execution_started
            report["fold_seconds"]=perf_counter()-fold_started
            write_json(folder/"fold_summary.json",report); reports.append(report)
            print(f"  {fit.status}: {len(fit.representatives)} representatives | {report['execution_status']} | {report['fold_seconds']:.1f}s",flush=True)
            del fit
    summary=dict(version=VERSION,stage="development",exclusive_cutoff=str(boundary),holdout_evaluated=False,
                 folds=reports,fold_count=len(folds),status="NO_COMPLETE_FOLDS" if not folds else
                 ("EXECUTION_NOT_CONFIGURED" if execution is None else ("EXECUTION_BLOCKED" if blocked else "DEVELOPMENT_COMPLETE")))
    if folds and execution is not None and not blocked:
        if isinstance(execution,(SessionSleeves,ContinuousPanelSleeves)):
            idx=pd.date_range(folds[0][0]+pd.Timedelta(days=1),folds[-1][1],freq="D")
            daily=pd.DataFrame(dict(strategy=np.cumprod(1+np.asarray(C)),equal=previous_e,trained=previous_t),index=idx)
        else:
            s,b=folds[0][2],folds[-1][3]
            first,end=folds[0][0],folds[-1][1]
            def replay(chunks,shadow):
                return execution.replay(research.index[s:b],real[s:b],research.iloc[s:b],
                            np.concatenate(chunks),np.concatenate(F),first,end,protocol,shadow=shadow,liquidate_end=True)
            daily,detail=replay(C,False)
            daily["equal"]=replay(E,True)[0].strategy
            daily["trained"]=replay(T,True)[0].strategy
            summary["execution_details"]=detail
        daily.to_csv(out/"daily.csv")
        summary["net_sharpe"]={c:sharpe(daily[c],protocol.clock.days_per_year) for c in daily if c!="last_observed_utc"}
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(12,6))
        dates=daily.last_observed_utc if "last_observed_utc" in daily else daily.index
        for c in daily:
            if c!="last_observed_utc": ax.plot(dates,daily[c],label=c)
        ax.axhline(1,color="gray",linestyle="--"); ax.legend();ax.grid(alpha=.2)
        ax.set(title="Development only — confirmed selections, net modeled costs",ylabel="Normalized equity",xlabel="Actual UTC")
        fig.tight_layout(); fig.savefig(out/"equity.png",dpi=150);plt.close(fig)
    summary["elapsed_seconds"]=perf_counter()-run_started
    write_json(out/"summary.json",summary)
    print(f"{summary['status']} — {out.resolve()}",flush=True)
    return out
