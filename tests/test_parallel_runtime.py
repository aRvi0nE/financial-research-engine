"""Parity of scheduling and memoization, not evidence of market edge."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.runtime import runtime, ordered_map
from research.general.inference import test_family, _bootstrap_batch
from research.general.pipeline import run_engine
from strategies.btc_residual import ResidualStudy, entry_states, execution_intents
from test_btc_residual import synthetic,hourly_study
from test_holding_horizons import protocol
from test_residual_tracks import plugin

def wide_synthetic(days=180):
    df=synthetic(days)
    p=df["close"].copy(); v=df["quote_volume"].copy()
    for j in range(3):
        p[f"EXTRA{j}"]=p[f"ALT{j}"]*(1+.01*np.sin(np.arange(len(p))/13))
        v[f"EXTRA{j}"]=1e6
    p.iloc[1300:1310,2]=np.nan
    return pd.concat({"close":p,"quote_volume":v},axis=1)

class RuntimeTests(unittest.TestCase):
    def test_entry_states_original_parity(self):
        rng=np.random.default_rng(42)
        z=rng.normal(size=5000)
        z[::13]=np.nan; z[::29]=np.inf; z[::17]=0.
        eligible=rng.random(len(z))>.12; beta=rng.random(len(z))>.2
        for threshold in (.5,1.,2.5):
            available=np.isfinite(z)
            d=pd.Series(np.where(available,-np.sign(z),np.nan)).ffill().fillna(0).to_numpy()
            d=np.where(eligible,d,0)
            i=np.arange(len(z)); reset=np.r_[True,d[1:]!=d[:-1]]
            last_reset=np.maximum.accumulate(np.where(reset,i,-1))
            q=eligible & beta & available & (np.abs(z)>=threshold)
            last=np.maximum.accumulate(np.where(q,i,-1))
            event=q & (np.r_[-1,last[:-1]]<last_reset)
            expected=np.where(available&beta,np.where(event,d,0),np.nan)
            state=np.where((last>=last_reset)&(d!=0),d,0).astype(np.int8)
            a,b=entry_states(z,eligible,beta,threshold)
            np.testing.assert_array_equal(a,expected)
            np.testing.assert_array_equal(b,state)
    def test_worker_observations_and_duration(self):
        d=wide_synthetic()
        study=hourly_study(beta_days=5,z_days=5)
        configs={f"{k}/{z}":{"lookback_bars":k,"z_threshold":z} for k in (3,8,16,32) for z in (1,1.5,2,2.5)}
        expected={}
        params=configs["3/1"]
        intents=execution_intents(study,d,"1h",params,1,d["close"].iloc[1000:],study.universe(d))
        for r in study.representations:
            h=("4h","12h","1d")
            expected[r]=(*study.observe(d,r,configs,h),study.holding_durations(d,r,configs))
        with runtime(2) as rt:
            for r in study.representations:
                a,b=study.observe(d,r,configs,h)
                self.assertIsNotNone(rt.processes)
                x,y,durations=expected[r]
                pd.testing.assert_frame_equal(a,x,check_exact=True)
                pd.testing.assert_frame_equal(b,y,check_exact=True)
                self.assertEqual(study.holding_durations(d,r,configs),durations)
            actual=execution_intents(study,d,"1h",params,1,d["close"].iloc[1000:],study.universe(d))
            for a,b in zip(actual,intents): np.testing.assert_array_equal(a,b)
            self.assertIsNotNone(rt.processes)
    def test_bootstrap_original_and_parallel_parity(self):
        rng=np.random.default_rng(5); nd=107
        batch=[(i,rng.normal(size=nd)) for i in range(7)]
        daily=np.column_stack([z for _,z in batch]);daily-=daily.mean(axis=0)
        prefix=np.vstack([np.zeros((1,len(batch))),np.cumsum(np.vstack([daily,daily]),axis=0)])
        sizes=np.full(int(np.ceil(nd/8)),8);sizes[-1]=nd-(len(sizes)-1)*8
        rng=np.random.default_rng(42)
        loc=np.array([rng.integers(0,nd,len(sizes)) for _ in range(4999)])
        expected=np.array([(prefix[x+sizes]-prefix[x]).sum(axis=0) for x in loc])
        _,boot,se,valid=_bootstrap_batch((batch,sizes,loc))
        np.testing.assert_array_equal(boot,expected)
        np.testing.assert_array_equal(se,expected.std(axis=0,ddof=1))
        _,streamed,stream_se,_=_bootstrap_batch((batch,sizes,(4999,nd,42)))
        np.testing.assert_array_equal(streamed,expected)
        np.testing.assert_array_equal(stream_se,se)
        t=pd.date_range("2020-01-01",periods=nd,freq="D",tz="UTC")
        rng=np.random.default_rng(55)
        panel=pd.DataFrame({str(i):rng.choice([-1,0,1],nd) for i in range(30)},index=t)
        target=pd.DataFrame({"4h":rng.normal(size=nd),"12h":rng.normal(size=nd)},index=t)
        p=replace(protocol("bullish"),holding_time_horizons=False,horizons=("4h","12h"),batch_size=7)
        plan=[("1h",c,h) for c in panel for h in target]
        baseline=test_family({"1h":panel},{"1h":target},plan,p,sparse=True)
        with runtime(4) as rt:
            actual=test_family({"1h":panel},{"1h":target},plan,p,sparse=True)
            self.assertIsNotNone(rt.threads)
        pd.testing.assert_frame_equal(baseline,actual,check_exact=True)
        self.assertEqual(baseline.attrs,actual.attrs)
    def test_shared_public_workflow(self):
        data=synthetic(340)
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        class Loader:
            def __init__(self,frame): self.frame=frame
            def load(self,source,cutoff): return self.frame.loc[self.frame.index<cutoff]
        def family(panels,targets,plan,p,sparse=False):
            rows=[dict(representation=r,candidate_id=c,future_window=h,contrast=k,
                       significant_positive=True,status="TESTED")
                  for r,c,h in plan for k in p.contrasts]
            out=pd.DataFrame(rows);out.attrs["tested_comparisons"]=len(out)
            return out
        def run(root,side,frame=data):
            config=plugin(study,Loader(frame))
            config=replace(config,identity={"side":side,"test":"shared"})
            return run_engine("test",config,protocol=protocol(side),
                cutoff=frame.index[-1],instrument_kind="futures",output_dir=root)
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=family) as mocked:
            root=Path(d)
            with runtime(1,share=False):
                original={s:run(root/"original"/s,s) for s in ("bullish","bearish")}
            self.assertEqual(mocked.call_count,4)
            mocked.reset_mock()
            with runtime(1,share=True):
                shared={s:run(root/"shared"/s,s) for s in ("bullish","bearish")}
                self.assertEqual(mocked.call_count,2)
                altered=data.copy()
                altered.iloc[-500,0]*=1.01
                changed=run(root/"changed","bullish",altered)
                self.assertEqual(mocked.call_count,4)
                self.assertNotIn("shared_computations_reused",json.loads((changed/"fold_01/selection_summary.json").read_text()))
            for side in original:
                a=original[side]/"fold_01";b=shared[side]/"fold_01"
                for name in ("discovery.csv","confirmation.csv","refinement_plan.csv","plateaus.csv","signal_groups.csv",
                             "selected_parameters.json","holding_time_calibration.csv","horizon_plan.json","frozen_observation_plan.json"):
                    self.assertEqual((a/name).read_bytes(),(b/name).read_bytes(),(side,name))
            second=json.loads((shared["bearish"]/"fold_01/selection_summary.json").read_text())
            self.assertEqual(second["shared_computations_reused"],["holding_time_calibration","discovery","confirmation"])
            self.assertEqual(second["status"],"CONFIRMED_PLATEAUS")

if __name__=="__main__": unittest.main()
