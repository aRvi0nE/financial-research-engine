import json,tempfile,shutil,unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from research.general.pipeline import run_engine,ContinuousPanelSleeves,_scope_identity
from research.general.perpetual_sleeves import PerpetualSettings
from research.general.fold_resume import same_code
from strategies.btc_residual import ResidualPerpetualLedger
from test_btc_residual import synthetic,hourly_study
from test_residual_tracks import plugin,protocol,mocked_family
from dataclasses import replace

class FoldResumeTest(unittest.TestCase):
    def test_completed_fold_recovery_and_funding_revalidation(self):
        from research.general.pipeline import select_fit
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        data=synthetic(160)
        class Loader:
            def load(self,source,cutoff): return data.loc[data.index<cutoff]
        p=replace(protocol("bullish"),evaluation_days=15)
        dates=pd.date_range(data.index[0].normalize(),data.index[-1],freq="8h")
        q=pd.DataFrame([(s,t,8,0.) for s in data["close"] for t in dates],columns=["symbol","funding_time","interval_hours","rate"])
        def funding_prefix(root,first,last,unit):
            return q[q.funding_time.between(first,last)]
        ex=ContinuousPanelSleeves(ResidualPerpetualLedger(study,PerpetualSettings("unused"),1),{"synthetic":True})
        def run(root,source=None):
            return run_engine("test",plugin(study,Loader()),execution=ex,protocol=p,
                cutoff=data.index[-1],instrument_kind="futures",output_dir=root,resume_run=source)
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=lambda *a,**kw:mocked_family(*a,**kw,both=False)),patch("research.general.perpetual_sleeves.read_funding",side_effect=funding_prefix):
            root=Path(d);original=run(root/"original")
            summary=json.loads((original/"summary.json").read_text())
            self.assertEqual(len(summary["folds"]),2)
            self.assertEqual(summary["folds"][0]["execution_status"],"EVALUATED")
            partial=root/"partial";shutil.copytree(original,partial)
            # Stop after selection but before execution: the completed
            # grouping must be reusable in addition to earlier complete folds.
            incomplete=partial/"fold_02"
            for name in ("training_execution","evaluation_execution","weight_fit"):
                shutil.rmtree(incomplete/name)
            for name in ("fold_summary.json","evaluation_daily_returns.csv"):
                (incomplete/name).unlink()
            (partial/"summary.json").unlink()
            # Simulate the audited predecessor's manifest, not an arbitrary source hash.
            m=json.loads((partial/"manifest.json").read_text());m["code"],ok=same_code(_scope_identity(None))
            self.assertTrue(ok)
            (partial/"manifest.json").write_text(json.dumps(m))
            with patch("research.general.pipeline.select_fit",wraps=select_fit) as selected:
                resumed=run(root/"resumed",partial)
                self.assertEqual(selected.call_count,1)
            pd.testing.assert_frame_equal(pd.read_csv(original/"daily.csv"),pd.read_csv(resumed/"daily.csv"),rtol=1e-10,atol=1e-12)
            self.assertEqual((partial/"fold_01"/"fold_summary.json").read_bytes(),(resumed/"fold_01"/"fold_summary.json").read_bytes())
            self.assertFalse((partial/"fold_02"/"fold_summary.json").exists())
            result=json.loads((resumed/"fold_02"/"selection_summary.json").read_text())
            self.assertIn("grouping_reused",result)
            self.assertEqual(result["representatives"],summary["folds"][1]["representatives"])
            q.loc[q.index[0],"rate"]=.002
            with self.assertRaisesRegex(ValueError,"funding content"):
                run(root/"changed",original)
