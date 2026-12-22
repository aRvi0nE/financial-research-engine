"""Hierarchical panel portfolio: separate inference, signal combination, allocation.

This is an execution/selection adapter for the existing outer engine, not a
second walk-forward runner. The provider owns tradable asset partitioning and
netted execution. All selections call the same mandatory select_fit gate.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
from .ledger_checkpoints import write_json,identity,content_hash
from .pipeline import ContinuousPanelSleeves, ExecutionBlocked
from .selection_pipeline import make_adapter, select_fit
from .sleeve_weights import fit_weights, static_returns


@dataclass
class AssetSelection:
    status: str
    representatives: tuple
    summary: dict
    assets: dict


def _fixed_split(data, protocol):
    return (data.index[0]+(data.index[-1]-data.index[0])*protocol.discovery_fraction).normalize()


def _checked(frame, start, end, labels):
    ix=pd.date_range(start+pd.Timedelta(days=1),end,freq="D")
    if not frame.index.equals(ix) or list(frame.columns)!=list(labels):
        raise ExecutionBlocked("Misaligned asset portfolio daily ledger.")
    if not np.isfinite(frame.to_numpy()).all() or (frame.to_numpy()<-1).any():
        raise ExecutionBlocked("Invalid asset portfolio daily ledger.")
    return frame



def _restore_artifacts(cache,out,key):
    """Validated local completed-stage artifact recovery."""
    import json,shutil
    out=Path(out)
    if not cache.exists(): return False
    record=json.loads((cache/"cache_identity.json").read_text())
    if record["key"]!=key: raise ValueError("Invalid asset stage checkpoint.")
    for name,digest in record["files"].items():
        src=cache/name
        if src.parent!=cache or not src.is_file() or content_hash(src)!=digest:
            raise ValueError("Invalid asset stage checkpoint artifact.")
    out.mkdir(parents=True,exist_ok=True)
    for name in record["files"]: shutil.copy2(cache/name,out/name)
    return True


def _save_artifacts(cache,out,key):
    import shutil,tempfile
    if cache.exists(): return
    cache.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix="partial_",dir=cache.parent))
    try:
        files={}
        for src in Path(out).iterdir():
            if src.is_file():
                shutil.copy2(src,tmp/src.name)
                files[src.name]=content_hash(tmp/src.name)
        write_json(tmp/"cache_identity.json",dict(key=key,files=files))
        try: tmp.rename(cache)
        except OSError:
            if not cache.is_dir(): raise
    finally:
        if tmp.exists(): shutil.rmtree(tmp)


def _fit_weights_cached(returns,out,annualization):
    """Reuse exact completed weight fits, including their diagnostic artifacts.

    Cache only the fixed training matrix, never evaluation data or a policy
    decision. Bind the input bytes, columns, code and package versions.
    """
    from .runtime import current
    import hashlib,json
    rt=current()
    out=Path(out)
    if rt is None or rt.checkpoints is None:
        return fit_weights(returns,out,annualization=annualization,static=True)
    from .pipeline import _scope_identity
    key=identity(dict(model="static_training_weights_v1",code=_scope_identity(None),
        versions=rt.checkpoints.versions,annualization=annualization,columns=list(returns.columns),
        dtypes=list(map(str,returns.dtypes)),
        data=hashlib.sha256(pd.util.hash_pandas_object(returns,index=True).to_numpy().tobytes()).hexdigest()))
    cache=rt.checkpoints.root/"asset_weights"/key
    if _restore_artifacts(cache,out,key):
        wr=json.loads((out/"weights.json").read_text())
        w=np.asarray(wr["weights"],float)
        if w.shape!=(returns.shape[1],) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
            raise ValueError("Invalid cached asset weights.")
        print("      Recovered exact training weight fit",flush=True)
        return w,wr
    w,wr=fit_weights(returns,out,annualization=annualization,static=True)
    _save_artifacts(cache,out,key)
    return w,wr


def _select_asset_track(data,adapter,protocol,out,key,family_size):
    """Same shared selection engine; exact completed local-track recovery."""
    from .runtime import current
    from .selection_pipeline import SelectedFit
    import json
    rt=current();cache=None;digest=None
    if key is not None and rt is not None and rt.checkpoints is not None:
        digest=identity(dict(model="asset_track_v1",scope=key,contrast=protocol.required_contrasts,
                             versions=rt.checkpoints.versions))
        cache=rt.checkpoints.root/"asset_selection"/digest
        if _restore_artifacts(cache,out,digest):
            summary=json.loads((out/"selection_summary.json").read_text())
            selected=summary.get("selected_signals",[])
            reps=tuple((x["representation"],x["candidate_id"]) for x in selected)
            bank={}
            for name in ("coarse_parameters.json","refinement_parameters.json"):
                path=out/name
                if path.exists(): bank.update(json.loads(path.read_text()))
            if len(reps)!=summary["representatives"] or any(
                any(bank[c][k]!=x[k] for k in ("value","coordinates","sweep")) for (_,c),x in zip(reps,selected)):
                raise ValueError("Incompatible recovered asset selection.")
            print("      Recovered exact completed asset track",flush=True)
            return SelectedFit(summary["status"],bank,reps,{}, {}, summary)
    fit=select_fit(data,adapter,protocol,out,shared_key=key)
    # The engine's adjusted_p is local maxT. Make the extra
    # family-wide correction visible to the researcher.
    for name in ("discovery.csv","confirmation.csv"):
        path=out/name
        if path.exists():
            table=pd.read_csv(path)
            if "adjusted_p" in table:
                table["asset_family_adjusted_p"]=np.minimum(1.,table.adjusted_p*family_size)
                table.to_csv(path,index=False)
    fit.selection_features.clear()
    if cache is not None: _save_artifacts(cache,out,digest)
    return fit


@dataclass(frozen=True)
class AssetPortfolioSleeves(ContinuousPanelSleeves):
    """Provider: roster(discovery), partition(prefix,symbol), prepare_phase.

    Every asset's long and short tracks share its maxT family and refinement
    plan. Bonferroni across the *frozen discovery roster* controls the extra
    cross-asset multiplicity. Asset portfolios are funded independently at
    each fold boundary, with no free cross-asset BTC netting.
    """
    def __post_init__(self):
        if not self.identity or not all(callable(getattr(self.ledger,k,None)) for k in
                ("roster","partition","selection_prefix","phase_context","prepare_phase")):
            raise ValueError("Explicit per-asset provider required.")

    def manifest(self):
        return {"model":"asset_hierarchical_panel",**self.identity}

    def select_fold(self, training, adapter, protocol, out, *, shared_key):
        cut=_fixed_split(training,protocol)
        discovery=training.loc[training.index<cut]
        roster=tuple(sorted(self.ledger.roster(discovery)))
        if len(set(roster))!=len(roster):
            raise ValueError("Duplicate assets in discovery roster.")
        if not protocol.joint_refinement_contrasts:
            raise ValueError("Asset portfolios require explicit directional track contrasts.")
        alpha=protocol.alpha/max(1,len(roster))
        write_json(out/"asset_family.json",dict(roster=roster,discovery_exclusive_end=str(cut),
                   family_size=len(roster),family_alpha=protocol.alpha,local_alpha=alpha,
                   method="within-asset joint maxT; Bonferroni across frozen discovery roster",
                   minimum_bootstrap_p=1/(protocol.n_boot+1)))
        if roster and alpha<=1/(protocol.n_boot+1):
            print("  WARNING: cross-asset alpha is at or below bootstrap resolution; no pass is possible.",flush=True)
        results={}; counts={}; all_reps=[]
        from .runtime import current
        rt=current()
        for i,s in enumerate(roster,1):
            if not isinstance(s,str) or not s.replace("_","").replace("-","").isalnum():
                raise ValueError("Invalid asset identifier.")
            print(f"  Asset selection {i}/{len(roster)}: {s} | local alpha {alpha:.6g}",flush=True)
            data=self.ledger.selection_prefix(self.ledger.partition(training,s),s)
            tracks={}
            if data.empty or data.index[0]>=cut:
                counts[s]={"status":"NO_PAIRED_PRICE_HISTORY_IN_DISCOVERY"}
                write_json(out/"asset_selection_progress.json",counts)
                continue
            for contrast in protocol.joint_refinement_contrasts:
                p=replace(protocol,alpha=alpha,required_contrasts=(contrast,))
                strategy=replace(adapter.strategy,identity={**adapter.strategy.identity,"asset":s,"side":contrast})
                a=make_adapter(strategy,p)
                # Same full local family for the two directions; the asset and
                # family size are bound to every persistent shared checkpoint.
                key=None if shared_key is None else (*shared_key,"asset",s,len(roster),alpha)
                side_folder=out/"assets"/s/contrast
                fit=_select_asset_track(data,a,p,side_folder,key,len(roster))
                tracks[contrast]=fit
                all_reps.extend((s,contrast,r,c) for r,c in fit.representatives)
                if rt is not None: rt.release_processes()
            results[s]=tracks
            counts[s]={k:dict(status=v.status,representatives=len(v.representatives),
                            coarse_significant=v.summary["coarse_significant"],
                            confirmation_significant=v.summary["confirmation_significant"],
                            plateaus=v.summary["plateaus"]) for k,v in tracks.items()}
            write_json(out/"asset_selection_progress.json",counts)
            del data
        summary=dict(status="CONFIRMED_PLATEAUS" if all_reps else "NO_CONFIRMED_ASSET_SIGNALS",
                     training_start=str(training.index[0]),training_end=str(training.index[-1]),
                     discovery_exclusive_end=str(cut),asset_family_size=len(roster),local_alpha=alpha,
                     representatives=len(all_reps),asset_count_with_signals=sum(any(f.representatives for f in t.values()) for t in results.values()),
                     asset_selection=counts)
        write_json(out/"selection_summary.json",summary)
        return AssetSelection(summary["status"],tuple(all_reps),summary,results)

    def prepare_fold(self,adapter,fit,training,evaluation,real_history,protocol,out,exe,*,history=None):
        if not fit.representatives:
            return None,None,dict(status="NO_SIGNALS",weights=[])
        if protocol.clock.market: raise ValueError("Asset portfolios require UTC.")
        if history is None: history=pd.concat([training,evaluation])
        start=training.index[0].ceil("D"); boundary=training.index[-1].floor("D")
        end=evaluation.index[-1].floor("D"); ann=protocol.clock.days_per_year
        # Freeze every inner fit and outer allocation before evaluating any asset.
        train={}; weights={}; reports={}; blocked={}
        context=self.ledger.phase_context(training,start,boundary)
        for symbol,tracks in fit.assets.items():
            if not any(t.representatives for t in tracks.values()): continue
            folder=out/"assets"/symbol
            try:
                phase=self.ledger.prepare_phase(self.ledger.partition(training,symbol),symbol,tracks,
                                                start,boundary,context,folder/"training_execution")
                labels=phase.labels
                print(f"    {symbol}: training {len(labels)} signal weights",flush=True)
                returns=_checked(phase.individual(),start,boundary,labels)
                w,wr=_fit_weights_cached(returns,folder/"signal_weight_fit",ann)
                wr["signal_labels"]=list(labels)
                wr["training_objective"]="fixed standalone signal sleeve returns; combined execution replayed separately"
                write_json(folder/"signal_weight_fit"/"weights.json",wr)
                # Exact combined ledger, NOT a weighted return approximation.
                combined=phase.combined({"trained":w})
                combined=_checked(combined,start,boundary,["trained"])
                train[symbol]=combined["trained"]
                weights[symbol]=(tuple(labels),w)
                reports[symbol]=wr
            except ExecutionBlocked as exc:
                # Missing training inputs are known before allocation. Do not
                # drop an asset later on the basis of its evaluation outcomes.
                blocked[symbol]=str(exc)
                write_json(folder/"training_execution_blocked.json",dict(reason=str(exc)))
                print(f"    {symbol}: BLOCKED TRAINING EXECUTION DATA: {exc}",flush=True)
            finally:
                phase=None
        context=None
        write_json(out/"asset_training_status.json",dict(blocked_training=blocked,eligible_assets=list(train)))
        if not train:
            raise ExecutionBlocked("All confirmed asset portfolios lack executable training data: "+str(blocked))
        train=pd.DataFrame(train)
        train.to_csv(out/"asset_training_daily_returns.csv")
        capital,wr=_fit_weights_cached(train,out/"weight_fit",ann)
        wr.update(asset_labels=list(train),signal_weights=reports,blocked_training_assets=blocked,
                  capital_policy="fixed asset capital at fold start; drift until next fold; no cross-asset BTC netting")
        # A trained inner combination is itself part of the tested policy,
        # even when there is only one asset and no outer optimizer needed.
        wr["asset_weight_fit_status"]=wr["status"]
        if any(v["status"]=="TRAINED" for v in reports.values()):
            wr["status"]="TRAINED"
        write_json(out/"weight_fit"/"weights.json",wr)
        # Exact same frozen asset universe across equal and trained policies.
        # Cash for assets with no confirmed signal; no replacement from eval.
        ev_equal={}; ev_trained={}
        context=self.ledger.phase_context(history,boundary,end)
        for j,symbol in enumerate(train,1):
            print(f"    Asset evaluation {j}/{len(train.columns)}: {symbol}",flush=True)
            labels,w=weights[symbol]
            try:
                phase=self.ledger.prepare_phase(self.ledger.partition(history,symbol),symbol,fit.assets[symbol],
                                                 boundary,end,context,out/"assets"/symbol/"evaluation_execution")
                if tuple(phase.labels)!=labels:
                    raise RuntimeError("Frozen signal identities changed.")
                f=_checked(phase.combined({"equal":np.full(len(w),1/len(w)),"trained":w}),
                           boundary,end,["equal","trained"])
            except ExecutionBlocked as exc:
                raise ExecutionBlocked(f"{symbol} evaluation: {exc}") from exc
            ev_equal[symbol]=f["equal"]; ev_trained[symbol]=f["trained"]
            phase=None
        e=pd.DataFrame(ev_equal);t=pd.DataFrame(ev_trained)
        e.to_csv(out/"asset_evaluation_equal_daily_returns.csv")
        t.to_csv(out/"asset_evaluation_trained_daily_returns.csv")
        from .execution import sharpe
        rows=[]
        for j,s in enumerate(train):
            def metrics(series):
                curve=pd.Series(np.cumprod(1+np.asarray(series,float)),index=series.index)
                return float(curve.iloc[-1]-1),sharpe(curve,ann)
            tr,ts=metrics(train[s]);er,es=metrics(e[s]);ar,ats=metrics(t[s])
            rows.append(dict(asset=s,representatives=len(weights[s][0]),equal_capital_weight=1/len(train.columns),
                             trained_capital_weight=float(capital[j]),training_trained_return=tr,training_trained_sharpe=ts,
                             evaluation_equal_return=er,evaluation_equal_sharpe=es,
                             evaluation_trained_return=ar,evaluation_trained_sharpe=ats))
        pd.DataFrame(rows).to_csv(out/"asset_portfolio_results.csv",index=False)
        return (pd.Series(static_returns(e,np.full(len(train.columns),1/len(train.columns))),index=e.index),
                pd.Series(static_returns(t,capital),index=t.index),wr)
