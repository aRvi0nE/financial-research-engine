import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.config import ResearchProtocol
from research.general.selection_pipeline import PanelStrategy, make_adapter,select_fit
from research.general.parameter_refinement import AxisRefinement,RefinementSpec
from research.general.perpetual_sleeves import replay_pairs,funding_arrays,PerpetualSettings,read_funding
from research.general.pipeline import ContinuousPanelSleeves, ExecutionBlocked, run_engine
from research.general.sleeve_weights import static_returns,fit_weights
from strategies.btc_residual import ResidualStudy, ResidualPerpetualLedger,execution_intents
from test_btc_residual import synthetic,hourly_study

def protocol(side):
    return ResearchProtocol(horizons=("4h",),block_days=4,n_boot=99,
        initial_days=120,evaluation_days=35,
        contrasts=("directional","bullish_vs_zero","bearish_vs_zero"),
        required_contrasts=(f"{side}_vs_zero",),
        joint_refinement_contrasts=("bullish_vs_zero","bearish_vs_zero"))

def plugin(study,loader=None):
    return PanelStrategy(study,RefinementSpec({"lookback_bars":AxisRefinement(integer=True),
        "z_threshold":AxisRefinement()}),loader,{"test":"independent sides"})

def mocked_family(panels,targets,plan,p,sparse=False,both=True):
    """Deterministic gates; not a claim about market significance."""
    coarse=len(plan)==16
    rows=[]
    for r,c,h in plan:
        for k in p.contrasts:
            sig=k=="bullish_vs_zero" and (not coarse or c=="0/p000")
            sig |= both and k=="bearish_vs_zero" and (not coarse or c=="0/p015")
            rows.append(dict(representation=r,candidate_id=c,future_window=h,contrast=k,
                             significant_positive=bool(sig),status="TESTED"))
    frame=pd.DataFrame(rows)
    frame.attrs.update(tested_comparisons=len(frame))
    return frame

class TrackTests(unittest.TestCase):
    def test_independent_shared_family_and_plateaus(self):
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        data=synthetic(150)
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=mocked_family):
            a=select_fit(data,make_adapter(plugin(study),protocol("bullish")),protocol("bullish"),Path(d)/"bull")
            b=select_fit(data,make_adapter(plugin(study),protocol("bearish")),protocol("bearish"),Path(d)/"bear")
            self.assertEqual(a.status,"CONFIRMED_PLATEAUS");self.assertEqual(b.status,"CONFIRMED_PLATEAUS")
            pa=pd.read_csv(Path(d)/"bull/refinement_plan.csv")
            pb=pd.read_csv(Path(d)/"bear/refinement_plan.csv")
            pd.testing.assert_frame_equal(pa.drop(columns="eligible_for_track"),pb.drop(columns="eligible_for_track"))
            self.assertFalse(pa.eligible_for_track.equals(pb.eligible_for_track))
            for fit,side in ((a,"bull"),(b,"bear")):
                c=fit.representatives[0][1]
                self.assertEqual(fit.bank[c]["value"]["lookback_bars"],6 if side=="bull" else 26)
                for scores in fit.selection_features.values():
                    self.assertTrue((scores.fillna(0)>=0).all().all())
    def test_no_bearish_seed_does_not_block_bullish(self):
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        data=synthetic(150)
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=lambda *a,**kw:mocked_family(*a,**kw,both=False)):
            a=select_fit(data,make_adapter(plugin(study),protocol("bullish")),protocol("bullish"),Path(d)/"bull")
            b=select_fit(data,make_adapter(plugin(study),protocol("bearish")),protocol("bearish"),Path(d)/"bear")
            self.assertEqual(a.status,"CONFIRMED_PLATEAUS")
            self.assertEqual(b.status,"NO_DISCOVERY_SEEDS")
            self.assertFalse((Path(d)/"bear/confirmation.csv").exists())
    def test_exact_costs_funding_and_directions(self):
        p=np.array([[100,100],[100,110],[100,120]],float)
        e=np.array([[True],[False],[False]])
        a=np.ones_like(e); beta=np.ones_like(e,float)
        rate=np.zeros_like(p);rate[1,1]=.01
        seen=rate!=0; fresh=np.ones_like(p,bool)
        for side in (1,-1):
            eq,detail=replay_pairs(p,e,a,beta,rate,seen,fresh,side,1,.001,.1)
            gross=1/1.001
            expected=1+side*.1*gross-side*.0055*gross-(1+1.1)*.001*gross
            self.assertAlmostEqual(eq[-1],expected)
            self.assertEqual(detail["entries"],1)
            self.assertEqual(detail["exits"],1)
        fresh[1,1]=False
        with self.assertRaises(ExecutionBlocked):
            replay_pairs(p,e,a,beta,rate,seen,fresh,1,1,.001,.1)
    def test_funding_schedule_and_hour_alignment(self):
        ix=pd.date_range("2020-01-01",periods=25,freq="h",tz="UTC")
        q=pd.DataFrame(dict(symbol="A",funding_time=ix[[0,8,24]],interval_hours=8,rate=.001))
        r,seen,fresh=funding_arrays(q,ix,["A"])
        self.assertTrue(fresh[:16,0].all());self.assertFalse(fresh[16:,0].any())
        self.assertEqual(r[8,0],.001)
        q.loc[1,"funding_time"]+=pd.Timedelta(milliseconds=1)
        r,seen,fresh=funding_arrays(q,ix,["A"])
        self.assertEqual(r[8,0],0.);self.assertEqual(r[9,0],.001)
        self.assertTrue(fresh[8,0])
    def test_static_allocation_not_daily_rebalance(self):
        x=np.array([[1.,0.],[-.5,0.]])
        rr=static_returns(x,np.array([.5,.5]))
        np.testing.assert_allclose(rr,[.5,-1/3])
        self.assertAlmostEqual(np.prod(1+rr),1.)
    def test_static_weight_training(self):
        rng=np.random.default_rng(42)
        df=pd.DataFrame(rng.normal([.001,.0005],.01,size=(250,2)),
            index=pd.date_range("2020-01-01",periods=250,freq="D",tz="UTC"))
        with tempfile.TemporaryDirectory() as d:
            w,summary=fit_weights(df,Path(d),static=True)
            self.assertEqual(summary["status"],"TRAINED")
            self.assertEqual(summary["pbo"]["status"],"TESTED")
            self.assertAlmostEqual(w.sum(),1.)
            self.assertEqual(summary["valid_windows"],17)
    def test_real_intents_and_public_workflow(self):
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        data=synthetic(160)
        class Loader:
            def load(self,source,cutoff): return data.loc[data.index<cutoff]
        p=protocol("bullish")
        # No funding parquet needed for this integration; use explicitly
        # synthetic zero-rate settlements on the correct cadence.
        dates=pd.date_range(data.index[0].normalize(),data.index[-1],freq="8h")
        funding=pd.DataFrame([(s,t,8,0.) for s in data["close"] for t in dates],
            columns=["symbol","funding_time","interval_hours","rate"])
        def funding_prefix(root,first,last,unit):
            return funding[funding.funding_time.between(first,last)]
        ex=ContinuousPanelSleeves(ResidualPerpetualLedger(study,PerpetualSettings("unused"),1),{"synthetic":True})
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=lambda *a,**kw:mocked_family(*a,**kw,both=False)),patch("research.general.perpetual_sleeves.read_funding",side_effect=funding_prefix):
            out=run_engine("test",plugin(study,Loader()),execution=ex,protocol=p,
                           cutoff=data.index[-1],instrument_kind="futures",output_dir=d)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["status"],"DEVELOPMENT_COMPLETE")
            self.assertFalse(summary["holdout_evaluated"])
            self.assertEqual(summary["folds"][0]["execution_status"],"EVALUATED")
            report=json.loads((out/"fold_01/evaluation_execution/ledger_summary.json").read_text())
            self.assertGreater(report[0]["entries"],0)
            self.assertEqual(report[0]["entries"],report[0]["exits"])
            self.assertTrue((out/"equity.png").exists())
    def test_funding_reader_no_holdout(self):
        try: import pyarrow
        except ImportError: self.skipTest("pyarrow unavailable")
        with tempfile.TemporaryDirectory() as d:
            dates=pd.date_range("2020-01-01",periods=5,freq="8h",tz="UTC")
            q=pd.DataFrame(dict(symbol="A",funding_time=dates,interval_hours=8,rate=.001))
            q.to_parquet(Path(d)/"fund.parquet",index=False)
            got=read_funding(d,dates[0],dates[2])
            self.assertEqual(len(got),3);self.assertEqual(got.funding_time.max(),dates[2])

if __name__=="__main__": unittest.main()
