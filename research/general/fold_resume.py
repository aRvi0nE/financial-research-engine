"""Immutable local-artifact recovery for the existing continuous panel route.

Only completed contiguous folds are carried forward. The original source
directory is never edited. No new choices are made from evaluated returns.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from .selection_reuse import normal
from .sleeve_weights import static_returns
from .ledger_checkpoints import content_hash

def read(path):
    return json.loads(Path(path).read_text())

def equal(a,b,what):
    if normal(a)!=normal(b): raise ValueError(f"Resume mismatch: {what}")

def compatible_codes(code):
    """Exact audited transitions, newest to oldest; no wildcard file hashes."""
    root=Path(__file__).resolve().parents[2]/"configs"
    history=[]
    for filename,revision in (("asset_portfolios_compat.json","opt_in_asset_portfolios_v1"),
                              ("observation_reconstruction_compat.json","exact_plateau_projection_v1"),
                              ("execution_optimization_compat.json","native_perpetual_replay_v1")):
        rec=read(root/filename)
        if rec.get("revision")!=revision: raise ValueError("Invalid execution compatibility record")
        changed=rec["changed"]
        if not all(code.get(key)==pair["new"] for key,pair in changed.items()):
            # A modified current revision must not normalize into an older
            # identity by omitting the failing audit link.
            return []
        code=dict(code)
        for key,pair in changed.items():
            if pair["old"] is None: del code[key]
            else: code[key]=pair["old"]
        history.append(code)
    return history

def same_code(code):
    history=compatible_codes(code)
    return (history[-1],True) if history else (code,False)

def validate_source(source,manifest):
    source=Path(source).expanduser().resolve()
    old=read(source/"manifest.json")
    for key in ("version","data_hash","exclusive_cutoff","development_start","development_end","rows",
                "instrument_kind","protocol","strategy","execution","holdout_evaluated"):
        equal(old[key],manifest[key],key)
    if old["code"]!=manifest["code"] and old["code"] not in compatible_codes(manifest["code"]):
        raise ValueError("Resume source code is not the exact current or audited predecessor revision")
    return source,old["code"]==manifest["code"]

def daily(path,expected,columns):
    f=pd.read_csv(path,index_col=0)
    f.index=pd.DatetimeIndex(pd.to_datetime(f.index,utc=True))
    if not f.index.equals(expected) or list(f.columns)!=columns:
        raise ValueError(f"Resume ledger dates or columns differ: {path}")
    values=f.to_numpy(float)
    if not np.isfinite(values).all() or (values<-1).any():
        raise ValueError(f"Resume ledger invalid returns: {path}")
    return f

def check_sleeves(folder,days,labels):
    f=daily(folder/"sleeve_daily_returns.csv",days,labels)
    ledger=read(folder/"ledger_summary.json")
    equal([d["representative"] for d in ledger],labels,"representative ledger ordering")
    expected=np.prod(1+f.to_numpy(float),axis=0)
    np.testing.assert_allclose([d["ending_equity"] for d in ledger],expected,atol=1e-12,rtol=1e-10)
    for d in ledger:
        if not d["modeled_liquidation"]:
            total=1+d["gross_price_pnl"]-d["trading_cost"]-d["funding_paid"]
            np.testing.assert_allclose(total,d["ending_equity"],atol=1e-11,rtol=1e-9)
        if d["entries"]!=d["exits"]: raise ValueError("Resume ledger not flat at phase boundary")
    return f

def completed(folder,i,l,r,a,b,real,training_start,decision,execution):
    """Return original report and validated aligned equal/trained/actual days."""
    report=read(folder/"fold_summary.json")
    if report["execution_status"] not in ("EVALUATED","CASH"): return None
    for key,val in dict(fold=i,fit_real_end=str(real[a-1]),evaluation_real_start=str(real[a]),evaluation_real_end=str(real[b-1])).items():
        equal(report[key],val,f"fold {i} {key}")
    sel=read(folder/"selection_summary.json")
    for key,val in sel.items(): equal(report[key],val,f"fold {i} selection {key}")
    expected=pd.date_range(l+pd.Timedelta(days=1),r,freq="D")
    f=daily(folder/"evaluation_daily_returns.csv",expected,["equal","trained","strategy"])
    labels=[f"{v['representation']}|{v['candidate_id']}" for v in sel.get("selected_signals",[])]
    equal(len(labels),report["representatives"],"representative count")
    wr=report["weight_fit"]
    if labels:
        if report["execution_status"]!="EVALUATED": raise ValueError("Nonempty fold reported as cash")
        equal(sel["selected_signals"],read(folder/"selected_parameters.json"),"selected parameters")
        # No training recomputation; verify saved weight identities and
        # reconstruct the actual evaluation equity from original sleeve paths.
        groups=pd.read_csv(folder/"signal_groups.csv")
        equal([f"{z.representation}|{z.candidate_id}" for z in groups[groups.representative.eq(True)].itertuples()],labels,"signal groups")
        equal(wr,read(folder/"weight_fit"/"weights.json"),"weight report")
        w=np.asarray(wr["weights"],float)
        if w.shape!=(len(labels),) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
            raise ValueError("Invalid recovered weights")
        # Legacy manifests did not record funding content hashes. New
        # phase records let us verify that the same funding prefix remains.
        fingerprint=getattr(execution.ledger,"funding_fingerprint",None)
        for phase,end in (("training_execution",l),("evaluation_execution",r)):
            marker=folder/phase/"phase_identity.json"
            if marker.exists():
                if not callable(fingerprint): raise ValueError("Cannot verify recorded phase funding")
                record=read(marker)
                equal(record["funding"],fingerprint(real[0],end),f"fold {i} {phase} funding content")
        check_sleeves(folder/"training_execution",pd.date_range(training_start+pd.Timedelta(days=1),l,freq="D"),labels)
        sleeves=check_sleeves(folder/"evaluation_execution",expected,labels)
        np.testing.assert_allclose(f["equal"],static_returns(sleeves,np.full(len(labels),1/len(labels))),rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(f["trained"],static_returns(sleeves,w),rtol=1e-9,atol=1e-12)
    elif report["execution_status"]!="CASH" or np.any(f.to_numpy()!=0):
        raise ValueError("Invalid cash fold")
    equal(report["prior_oos_validation"]["significant_improvement"],decision["significant_improvement"],"causal prior weight policy gate")
    policy="trained" if decision["significant_improvement"] and wr["status"]=="TRAINED" else "equal"
    equal(report["weight_policy"],policy,"weight policy")
    np.testing.assert_allclose(f["strategy"],f[policy],rtol=1e-10,atol=1e-12)
    return report,f

def copy_completed(source,dest):
    shutil.copytree(source,dest)
    # Historical outputs were trusted local artifacts; record hashes of
    # what was actually carried forward for future audit.
    return {str(p.relative_to(dest)):content_hash(p) for p in sorted(dest.rglob("*")) if p.is_file()}

def copy_incomplete(source,dest):
    # Only native per-rep files have an authenticated phase identity.
    # Neither uncompleted selections nor partial legacy ledger CSVs qualify.
    for phase in ("training_execution","evaluation_execution"):
        path=source/phase/"representatives"
        if path.is_dir():
            shutil.copytree(path,dest/phase/"representatives")
            marker=source/phase/"phase_identity.json"
            if marker.exists(): shutil.copy2(marker,dest/phase/"phase_identity.json")
