"""Explicit, fail-closed reuse of completed selection-only development runs.

Only the audited v3 selection implementation (or the exact current code)
is accepted. No re-optimisation, new evidence, or holdout exposure.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .inference import KEYS

def normal(x):
    return json.loads(json.dumps(x,default=str,allow_nan=False))

def read(path):
    return json.loads(Path(path).read_text())

def equal(saved,expected,description):
    if normal(saved)!=normal(expected):
        raise ValueError(f"Cached selection mismatch: {description}. Run without --reuse-selection to rebuild.")

def table(folder,name,expected):
    cached=pd.read_csv(folder/name,keep_default_na=False)
    if list(cached.columns)!=list(expected.columns) or len(cached)!=len(expected):
        raise ValueError(f"Cached selection mismatch: {name} schema/length.")
    # Compare CSV representations, using exact candidate IDs and numeric tolerance.
    import io
    fresh=pd.read_csv(io.StringIO(expected.to_csv(index=False)),keep_default_na=False)
    pd.testing.assert_frame_equal(cached,fresh,check_dtype=False,rtol=1e-10,atol=1e-12)

def inference(folder,name,plan,p,summary,key):
    t=pd.read_csv(folder/name)
    expected=[(r,c,h,z) for r,c,h in plan for z in p.contrasts]
    if list(t[KEYS].itertuples(index=False,name=None))!=expected:
        raise ValueError(f"Cached selection mismatch: {name} comparison family.")
    tested=t.status.eq("TESTED")
    if not t.status.isin(["TESTED","NOT_TESTABLE"]).all() or not t.significant_positive.isin([True,False]).all():
        raise ValueError("Invalid cached inference status.")
    z=t.loc[tested]
    if not np.isfinite(z[["statistic","adjusted_p","effect_pct"]]).all().all() or not z.adjusted_p.between(0,1).all():
        raise ValueError("Invalid cached inference statistics.")
    if not np.array_equal(t.significant_positive.to_numpy(bool),(tested&(t.statistic>0)&(t.adjusted_p<p.alpha)).to_numpy()):
        raise ValueError("Invalid cached significance gate.")
    meta=summary[key]
    equal(meta["tested_comparisons"],int(tested.sum()),name+" tested count")
    equal(meta["planned_comparisons"],len(t),name+" planned count")
    t.attrs.update(meta)
    return t

def validate_run(path,expected,folds,real):
    path=Path(path).expanduser().resolve()
    old=read(path/"manifest.json"); summary=read(path/"summary.json")
    for key in ("version","data_hash","exclusive_cutoff","development_start","development_end","rows",
                "instrument_kind","protocol","strategy","holdout_evaluated"):
        equal(old[key],expected[key],key)
    allowed=read(Path(__file__).with_name("audited_selection_code.json"))
    if old["code"]!=expected["code"] and old["code"] not in allowed:
        raise ValueError("Cached selection source is not an audited compatible engine version.")
    equal(old["execution"],None,"selection-only manifest")
    equal(summary["status"],"EXECUTION_NOT_CONFIGURED","completed selection-only status")
    equal(summary["holdout_evaluated"],False,"summary holdout status")
    equal(summary["exclusive_cutoff"],expected["exclusive_cutoff"],"summary cutoff")
    equal(summary["fold_count"],len(folds),"fold count")
    equal(len(summary["folds"]),len(folds),"fold list length")
    for i,(_,_,a,b) in enumerate(folds,1):
        f=summary["folds"][i-1]
        folder=path/f"fold_{i:02d}"
        equal(read(folder/"fold_summary.json"),f,f"fold {i} summary")
        for key,val in dict(fold=i,fit_real_end=str(real[a-1]),evaluation_real_start=str(real[a]),evaluation_real_end=str(real[b-1])).items():
            equal(f[key],val,f"fold {i} {key}")
        s=read(folder/"selection_summary.json")
        for key,val in s.items():
            equal(f[key],val,f"fold {i} {key}")
    return path,hashlib.sha256((path/"manifest.json").read_bytes()).hexdigest()

def reconstruct(adapter,data,frozen,bank,start,plateaus,confirmed):
    # All persistent forecasts have warm-up only; the original common
    # intersection is a suffix of the complete-target event sequence.
    # Rebuild just the actual plateau midpoints, not the thousands of tests.
    keys=set(plateaus.candidate_id)
    small={c:v for c,v in bank.items() if c in keys}
    panels,targets,refs=adapter.observations(data,frozen,small,start=start)
    ns=confirmed.loc[confirmed.status.eq("TESTED"),"observations"].unique()
    if len(ns)!=1 or ns[0]<=0:
        raise ValueError("Cached persistent confirmation does not have a single common observation count.")
    n=int(ns[0])
    for r in panels:
        if len(panels[r])<n: raise ValueError("Cached confirmation observations unavailable.")
        panels[r]=panels[r].iloc[-n:]; targets[r]=targets[r].iloc[-n:]
    # Verify the exact counts, means and directional effect at every plateau midpoint.
    for r,c,h in plateaus[["representation","candidate_id","future_window"]].itertuples(index=False,name=None):
        x=panels[r][c].to_numpy(); y=targets[r][h].to_numpy()
        rows=confirmed[(confirmed.representation==r)&(confirmed.candidate_id==c)&(confirmed.future_window==h)]
        for row in rows.itertuples():
            u=x==1; d=x==-1
            if (n,int(u.sum()),int(d.sum()))!=(row.observations,row.bullish_count,row.bearish_count):
                raise ValueError("Cached plateau signal counts changed.")
            means=[100*y[u].mean() if u.any() else np.nan,100*y[d].mean() if d.any() else np.nan]
            if not np.allclose(means,[row.bullish_mean_pct,row.bearish_mean_pct],equal_nan=True,rtol=1e-10,atol=1e-12):
                raise ValueError("Cached plateau signal means changed.")
            if row.status=="TESTED":
                if row.contrast=="bullish_vs_zero": effect=means[0]
                elif row.contrast=="bearish_vs_zero": effect=-means[1]
                elif np.isin(x,[-1,1]).all(): effect=means[0]-means[1]
                else:
                    z=x-x.mean(); effect=200*np.mean(z*(y-y.mean()))/np.mean(z*z)
                if not np.isclose(effect,row.effect_pct,rtol=1e-10,atol=1e-12):
                    raise ValueError("Cached plateau effect changed.")
    return panels,targets,refs


def recover_panel_grouping(folder,summary,frozen,bank,discovery,confirmation,plan,plateaus,protocol):
    """Reuse completed grouping only after the caller verifies source manifest.

    Historical local results did not have original content hashes; validate
    the exact current inference tables, frozen family and parameters, then
    reapply the deterministic cluster rule to their recorded correlations.
    Record content hashes of what is actually imported. No observations or
    out-of-sample results are used to choose representatives.
    """
    folder=Path(folder)
    names=("selection_summary.json","frozen_observation_plan.json","refinement_parameters.json",
           "discovery.csv","confirmation.csv","refinement_plan.csv","plateaus.csv",
           "signal_groups.csv","signal_correlations.csv","selected_parameters.json")
    if not all((folder/n).is_file() for n in names): return None
    prior=read(folder/"selection_summary.json")
    if prior.get("status")!="CONFIRMED_PLATEAUS": return None
    try:
        # Metadata/timings and cache hit records vary independently of the method.
        keys=("training_start","training_end","discovery_exclusive_end","confirmation_start","embargo_days",
              "coarse_significant","planned_refinement","confirmation_significant","plateaus",
              "discovery_family","confirmation_family","horizon_plan","track")
        for key in keys: equal(prior.get(key),summary.get(key),key)
        equal(read(folder/"frozen_observation_plan.json"),frozen,"frozen observation plan")
        equal(read(folder/"refinement_parameters.json"),bank,"full parameter bank")
        for name,value in (("discovery.csv",discovery),("confirmation.csv",confirmation),
                           ("refinement_plan.csv",plan),("plateaus.csv",plateaus)):
            table(folder,name,value)
        from .signal_study import groups_from_saved_correlations
        corr=pd.read_csv(folder/"signal_correlations.csv",index_col=0,float_precision="round_trip")
        members=groups_from_saved_correlations(plateaus,corr,protocol.correlation_threshold)
        table(folder,"signal_groups.csv",members)
        reps=[(r,c) for r,c in members.loc[members.representative.eq(True),["representation","candidate_id"]].itertuples(index=False,name=None)]
        chosen=[dict(representation=r,candidate_id=c,**bank[c]) for r,c in reps]
        equal(chosen,read(folder/"selected_parameters.json"),"selected parameters")
        equal(chosen,prior["selected_signals"],"selection summary representatives")
        equal(len(reps),prior["representatives"],"representative count")
    except (ValueError,KeyError,AssertionError,OSError) as exc:
        # CSV precision at exact clustering ties can make reapplying a
        # saved matrix inconclusive. Use the actual observation projection.
        print(f"    Saved grouping not reusable ({type(exc).__name__}); rebuilding exact plateau columns",flush=True)
        return None
    return members,corr,{n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names}
