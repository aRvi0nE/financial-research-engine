import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.config import ResearchProtocol
from research.general.pipeline import run_engine, ContinuousPanelSleeves
from research.general.perpetual_sleeves import PerpetualSettings
from strategies.btc_residual import ResidualPerpetualLedger
from research.general.holding_horizons import duration_summary,horizon_grid,build_plan
from research.general.selection_pipeline import make_adapter,select_fit
from strategies.btc_residual import ResidualStudy,holding_samples
from test_btc_residual import synthetic,hourly_study
from test_residual_tracks import plugin

def protocol(side):
    return ResearchProtocol(horizons=(),holding_time_horizons=True,block_days=4,
        n_boot=99,initial_days=300,evaluation_days=35,
        contrasts=("directional","bullish_vs_zero","bearish_vs_zero"),
        required_contrasts=(side+"_vs_zero",),
        joint_refinement_contrasts=("bullish_vs_zero","bearish_vs_zero"))

class HoldingHorizonTests(unittest.TestCase):
    def test_right_censor_and_retry(self):
        # Entry at 1, exit requested at 3 but no quote until 5; a new event
        # at 4 cannot enter; entry at 6 remains open until the cut at 8.
        event=[0,1,0,0,1,0,1,0,0]
        active=[0,1,1,0,1,1,1,1,1]
        valid=[1,1,1,0,0,1,1,1,1]
        self.assertEqual(holding_samples(event,active,valid),([4,2],[True,False]))
        x=duration_summary([2,4,8,10],[True,False,True,False])
        self.assertEqual(x["completed_mean_hours"],5.)
        self.assertEqual(x["km_p50_hours"],8.)
        self.assertIsNone(x["km_p90_hours"])
        self.assertIsNone(duration_summary([1,2,3],[False,False,False])["km_p50_hours"])
    def test_grid_rounding_and_dedup(self):
        hs,q=horizon_grid([6,12,24],"1h")
        self.assertEqual(q["p50_hours"],12.)
        self.assertEqual(hs,("2h","5h","9h","12h","18h","36h","3d"))
        hs,_=horizon_grid([1,1,1],"4h")
        self.assertEqual(hs,("4h",))
        self.assertEqual(horizon_grid([],"4h"),((),None))
    def test_side_union_and_minimum_block(self):
        class Study:
            def holding_durations(self,data,r,configs):
                return {(c,s):([4 if s==1 else 600]*3,[True]*3)
                        for c in configs for s in (-1,1)}
        a,own,union,all_h,block,_=build_plan(Study(),None,{"a":{"k":1}},("1h","4h"),
            ("bullish_vs_zero","bearish_vs_zero"),84)
        self.assertEqual(len(a),4)
        self.assertIn("100d",own["bearish_vs_zero"]["1h"])
        self.assertNotIn("100d",own["bullish_vs_zero"]["1h"])
        self.assertIn("100d",union["1h"])
        self.assertEqual(block,200)
    def test_calibration_only_and_joint_plan(self):
        data=synthetic(300)
        study=hourly_study(beta_days=5,z_days=5)
        calls=[]
        # Force all eligible hypotheses significant to exercise refinement
        # and plateau geometry; separately check actual inference below.
        def family(panels,targets,plan,p,sparse=False):
            calls.append((list(plan),p.block_days,
                          min(x.index.get_level_values("timestamp").min() for x in panels.values())))
            for r,c,h in plan: self.assertIn(h,targets[r].columns)
            rows=[dict(representation=r,candidate_id=c,future_window=h,contrast=k,
                       significant_positive=True,status="TESTED")
                  for r,c,h in plan for k in p.contrasts]
            out=pd.DataFrame(rows);out.attrs["tested_comparisons"]=len(out)
            return out
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=family):
            root=Path(d)
            p=protocol("bullish")
            fit=select_fit(data,make_adapter(plugin(study),p),p,root/"bull")
            self.assertEqual(fit.status,"CONFIRMED_PLATEAUS",fit.summary)
            plan=json.loads((root/"bull/horizon_plan.json").read_text())
            boundary=pd.Timestamp(plan["calibration_exclusive_end"])
            self.assertGreaterEqual(calls[0][2],boundary)
            self.assertEqual(calls[0][1],plan["effective_block_days"])
            q=protocol("bearish")
            b=select_fit(data,make_adapter(plugin(study),q),q,root/"bear")
            self.assertEqual(b.status,"CONFIRMED_PLATEAUS",b.summary)
            self.assertEqual(plan,json.loads((root/"bear/horizon_plan.json").read_text()))
            self.assertEqual(calls[0][0],calls[2][0])
            self.assertEqual(calls[1][0],calls[3][0])
            for side,folder in (("bullish_vs_zero","bull"),("bearish_vs_zero","bear")):
                t=pd.read_csv(root/folder/"plateaus.csv")
                self.assertGreater(len(t),0)
                for r,g in t.groupby("representation"):
                    self.assertLessEqual(set(g.future_window),set(plan["by_track"][side][r]["horizons"]))
            # Replace every post-calibration price with a different value;
            # the plan cannot change, regardless of statistical outcomes.
            altered=data.copy()
            altered.loc[altered.index>=boundary,("close","ALT0")]*=2.
            fit=select_fit(altered,make_adapter(plugin(study),p),p,root/"altered")
            self.assertEqual(plan,json.loads((root/"altered/horizon_plan.json").read_text()))
            c=pd.read_csv(root/"bull/holding_time_calibration.csv")
            self.assertTrue(c.used_for_horizon_plan.any())
            self.assertGreater(c.completed.sum(),0)
    def test_public_workflow_with_execution(self):
        data=synthetic(340)
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        class Loader:
            def load(self,source,cutoff): return data.loc[data.index<cutoff]
        p=protocol("bullish")
        # Force significance to verify automatic routing, not predictive power.
        def family(panels,targets,plan,p,sparse=False):
            rows=[dict(representation=r,candidate_id=c,future_window=h,contrast=k,
                       significant_positive=True,status="TESTED")
                  for r,c,h in plan for k in p.contrasts]
            out=pd.DataFrame(rows);out.attrs["tested_comparisons"]=len(out)
            return out
        dates=pd.date_range(data.index[0].normalize(),data.index[-1],freq="8h")
        funding=pd.DataFrame([(s,t,8,0.) for s in data["close"] for t in dates],
            columns=["symbol","funding_time","interval_hours","rate"])
        def funding_prefix(root,first,last,unit):
            return funding[funding.funding_time.between(first,last)]
        ex=ContinuousPanelSleeves(ResidualPerpetualLedger(study,PerpetualSettings("unused"),1),{"synthetic":True})
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=family),patch("research.general.perpetual_sleeves.read_funding",side_effect=funding_prefix):
            out=run_engine("test",plugin(study,Loader()),execution=ex,protocol=p,
                cutoff=data.index[-1],instrument_kind="futures",output_dir=d)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["status"],"DEVELOPMENT_COMPLETE")
            self.assertFalse(summary["holdout_evaluated"])
            self.assertEqual(summary["folds"][0]["execution_status"],"EVALUATED")
            self.assertTrue((out/"fold_01/horizon_plan.json").exists())
            self.assertTrue((out/"equity.png").exists())
    def test_actual_inference_and_horizon_locality(self):
        data=synthetic(300)
        study=hourly_study(beta_days=5,z_days=5)
        p=protocol("bullish")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            fit=select_fit(data,make_adapter(plugin(study),p),p,root)
            self.assertGreater(fit.summary["discovery_family"]["tested_comparisons"],0,fit.summary)
            t=pd.read_csv(root/"discovery.csv")
            plan=json.loads((root/"horizon_plan.json").read_text())
            for r,g in t.groupby("representation"):
                self.assertEqual(set(g.future_window),set(plan["joint_horizons"][r]))
            self.assertEqual(t.duplicated(["representation","candidate_id","future_window","contrast"]).sum(),0)

if __name__=="__main__": unittest.main()
