"""Preserve original observation membership, grouping and resume source."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.selection_pipeline import make_adapter,select_fit
from research.general.runtime import runtime
from research.general.selection_reuse import recover_panel_grouping
from test_btc_residual import hourly_study
from test_parallel_runtime import wide_synthetic
from test_residual_tracks import plugin,protocol,mocked_family

class ProjectionTests(unittest.TestCase):
    def test_exact_projection_with_different_warmup_and_missing_prices(self):
        study=hourly_study(beta_days=5,z_days=5)
        data=wide_synthetic(150)
        cfg={f"{k}/{z}":{"lookback_bars":k,"z_threshold":z}
             for k in (3,8,16,120) for z in (1.,1.5,2.,2.5)}
        ids=["120/2.5","120/1.0"]
        horizons=("4h","12h","1d")
        for r in study.representations:
            full,target=study.observe(data,r,cfg,horizons)
            small,y=study.observe_subset(data,r,cfg,horizons,selected=ids)
            pd.testing.assert_frame_equal(full.loc[:,ids],small,check_exact=True)
            pd.testing.assert_frame_equal(target,y,check_exact=True)
            # Merely giving the provider a smaller bank would discard early
            # rows when only the short lookback had warmed up.
            wrong,_=study.observe(data,r,{c:cfg[c] for c in ids},horizons)
            self.assertGreater(len(full),len(wrong))

    def test_cached_grouping_recovery_and_fallback(self):
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",))
        data=wide_synthetic(150)
        p=protocol("bullish")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); a=root/"a"; b=root/"b"; c=root/"c"; cp=root/"cp"
            with runtime(1,checkpoint_dir=cp),patch("research.general.selection_pipeline.test_family",side_effect=mocked_family):
                first=select_fit(data,make_adapter(plugin(study),p),p,a,shared_key=("scope",1))
            self.assertEqual(first.status,"CONFIRMED_PLATEAUS")
            with runtime(1,checkpoint_dir=cp),patch("research.general.selection_pipeline.test_family",side_effect=AssertionError("repeated inference")),patch.object(type(study),"observe_subset",side_effect=AssertionError("repeated observations")),patch.object(type(study),"observe",side_effect=AssertionError("repeated full observations")):
                second=select_fit(data,make_adapter(plugin(study),p),p,b,shared_key=("scope",1),grouping_source=a)
            self.assertEqual(first.representatives,second.representatives)
            self.assertIn("grouping_reused",second.summary)
            self.assertEqual(second.selection_features,{})
            pd.testing.assert_frame_equal(pd.read_csv(a/"signal_groups.csv"),pd.read_csv(b/"signal_groups.csv"))
            # A changed source file cannot silently select different signals.
            chosen=json.loads((a/"selected_parameters.json").read_text())
            chosen[0]["candidate_id"]="corrupted"
            (a/"selected_parameters.json").write_text(json.dumps(chosen))
            with runtime(1,checkpoint_dir=cp),patch("research.general.selection_pipeline.test_family",side_effect=AssertionError("repeated inference")),patch.object(type(study),"observe",side_effect=AssertionError("rebuilt full panel")):
                third=select_fit(data,make_adapter(plugin(study),p),p,c,shared_key=("scope",1),grouping_source=a)
            self.assertEqual(first.representatives,third.representatives)
            self.assertNotIn("grouping_reused",third.summary)
            for r,features in first.selection_features.items():
                pd.testing.assert_frame_equal(features,third.selection_features[r],check_exact=True)
            pd.testing.assert_frame_equal(pd.read_csv(a/"signal_groups.csv"),pd.read_csv(c/"signal_groups.csv"))

if __name__=="__main__": unittest.main()
