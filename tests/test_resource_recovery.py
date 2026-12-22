"""Exact resource changes and cross-process-stage recovery on synthetic data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.resource_arrays import work_array,panel_digest,read_cached_panel
from research.general.runtime import runtime
from research.general.checkpoints import Checkpoints
from research.general import run_engine
from dataclasses import replace
from test_btc_residual import synthetic,hourly_study
from test_holding_horizons import protocol
from test_residual_tracks import plugin


class RecoveryTests(unittest.TestCase):
    def test_hash_streaming_and_mapped_array(self):
        data=synthetic(5)
        data.iloc[1,0]=np.nan
        old=hashlib.sha256(pd.util.hash_pandas_object(data,index=True).to_numpy().tobytes()).hexdigest()
        self.assertEqual(panel_digest(data,chunk=7),old)
        with tempfile.TemporaryDirectory() as d:
            with runtime(1,scratch_dir=d):
                values=work_array((20,10),np.float64,fill=0,threshold=1)
                self.assertIsInstance(values,np.memmap)
                values[2,3]=.1
                self.assertEqual(values[2,3],.1)
                self.assertFalse(list(Path(d).iterdir()))

    def test_cache_parity_with_file_backed_columns(self):
        try: import pyarrow
        except ImportError: self.skipTest("pyarrow unavailable")
        ix=pd.date_range("2020-01-01 00:05",periods=50,freq="5min",tz="UTC",name="timestamp")
        f=pd.DataFrame({"BTCUSDT":np.arange(len(ix),dtype=float)+100,"ALT":np.linspace(1.,2.,len(ix))},index=ix)
        f.iloc[2,1]=np.nan
        frame=pd.concat({"close":f,"quote_volume":f*3.2,"universe_eligible":f[["ALT"]].notna()},axis=1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"cache.parquet";frame.to_parquet(path)
            with runtime(1,scratch_dir=d):
                result=read_cached_panel(path,ix)
                pd.testing.assert_frame_equal(result,pd.read_parquet(path).set_axis(ix),check_exact=True)
                self.assertEqual(panel_digest(result),panel_digest(frame))
                with self.assertRaises(ValueError):read_cached_panel(path,ix[1:])

    def test_checkpoint_roundtrip_and_integrity(self):
        f=pd.DataFrame(dict(text=["a","b"],value=[np.nan,.12345678901234567],count=[1,2],passed=[True,False]))
        f.attrs.update(family_p=.001,tested_comparisons=2)
        key=(("scope",1),"discovery",None)
        with tempfile.TemporaryDirectory() as d:
            store=Checkpoints(d);store.put(key,f)
            got=Checkpoints(d).get(key)
            pd.testing.assert_frame_equal(f,got,check_exact=True)
            self.assertEqual(f.attrs,got.attrs)
            self.assertIsNone(store.get((("other",1),"discovery",None)))
            path=store.path(key); record=json.loads(path.read_text());record["payload"]+=" "
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):store.get(key)

    def test_execution_only_checkpoint_transition(self):
        from research.general.pipeline import _selection_checkpoint_code,_scope_identity
        current=_scope_identity(None)
        prior,compatible=_selection_checkpoint_code(current)
        self.assertTrue(compatible)
        self.assertNotEqual(prior,current)
        from research.general.fold_resume import same_code
        legacy,optimized=same_code(current)
        self.assertTrue(optimized)
        actual_changes={k for k in legacy if legacy[k]!=prior[k]}
        self.assertEqual(actual_changes,{"research/general/pipeline.py","research/general/perpetual_sleeves.py","strategies/btc_residual.py"})
        changed_keys={k for k in current if current.get(k)!=legacy.get(k)}
        for name in changed_keys:
            changed={**current,name:"changed"}
            value,compatible=_selection_checkpoint_code(changed)
            self.assertFalse(compatible);self.assertEqual(value,changed)
        # Other source changes remain bound to the identity.
        extra={**current,"research/general/inference.py":"changed"}
        value,compatible=_selection_checkpoint_code(extra)
        self.assertTrue(compatible)
        self.assertEqual(value["research/general/inference.py"],"changed")

    def test_new_runtime_resumes_selection_without_inference(self):
        data=synthetic(340)
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        class Loader:
            def load(self,source,cutoff): return data.loc[data.index<cutoff]
        def family(panels,targets,plan,p,sparse=False):
            f=pd.DataFrame([dict(representation=r,candidate_id=c,future_window=h,contrast=k,
                        significant_positive=True,status="TESTED") for r,c,h in plan for k in p.contrasts])
            f.attrs["tested_comparisons"]=len(f);return f
        cfg=replace(plugin(study,Loader()),identity={"side":"bullish","test":"persistent"})
        def run(root):
            return run_engine("test",cfg,protocol=protocol("bullish"),cutoff=data.index[-1],
                              instrument_kind="futures",output_dir=root)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); checkpoints=root/"checkpoints"
            # Write checkpoints under the exact pre-funding-fix scope,
            # then resume under real current code identity.
            from research.general.pipeline import _selection_checkpoint_code,_scope_identity
            prior,compatible=_selection_checkpoint_code(_scope_identity(None))
            self.assertTrue(compatible)
            with patch("research.general.pipeline._scope_identity",return_value=prior),patch("research.general.selection_pipeline.test_family",side_effect=family) as mocked:
                with runtime(1,checkpoint_dir=checkpoints): original=run(root/"first")
                self.assertEqual(mocked.call_count,2)
            with patch("research.general.selection_pipeline.test_family",side_effect=AssertionError("Should reuse completed phase")):
                with runtime(1,checkpoint_dir=checkpoints): resumed=run(root/"second")
            self.assertIn("selection_checkpoint_compatibility",json.loads((resumed/"manifest.json").read_text()))
            a=original/"fold_01";b=resumed/"fold_01"
            for name in ("holding_time_calibration.csv","horizon_plan.json","discovery.csv","confirmation.csv","refinement_plan.csv","plateaus.csv","signal_groups.csv","selected_parameters.json"):
                self.assertEqual((a/name).read_bytes(),(b/name).read_bytes(),name)
            info=json.loads((b/"selection_summary.json").read_text())
            self.assertEqual(info["persistent_checkpoints_reused"],["holding_time_calibration","discovery","confirmation"])
            self.assertEqual(info["status"],"CONFIRMED_PLATEAUS")

if __name__=="__main__": unittest.main()
