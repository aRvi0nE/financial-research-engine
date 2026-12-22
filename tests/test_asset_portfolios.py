"""Hierarchy integration and exact netting/accounting; synthetic data only."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from configs.btc_residual_assets import CONFIG
from research.general.asset_portfolios import AssetPortfolioSleeves
from research.general.asset_pair_native import aggregate_targets,filled_intervals,replay_asset
from research.general.pipeline import ExecutionBlocked,run_engine
from research.general.perpetual_sleeves import PerpetualSettings,replay_pairs
from research.general.sleeve_weights import static_returns
from strategies.residual_asset_portfolio import ResidualAssetPortfolios
from test_btc_residual import hourly_study,synthetic
from test_residual_tracks import protocol,plugin,mocked_family


class AssetPortfolioTests(unittest.TestCase):
    def test_config_preserves_grid_split_cost_and_both_tracks(self):
        from configs.btc_residual import _BASE,STUDY,SETTINGS
        self.assertEqual(CONFIG["protocol"],_BASE["protocol"])
        self.assertEqual(CONFIG["cutoff"],_BASE["cutoff"])
        self.assertEqual(CONFIG["strategy"].study,STUDY)
        self.assertEqual(CONFIG["execution"].ledger.settings,SETTINGS)

    def test_signal_strength_and_cancellation(self):
        iv=[np.array([[0,4,1.]]),np.array([[1,3,3.]]),np.array([[2,4,2.]])]
        target=aggregate_targets(5,iv,[1,1,-1],[.2,.3,.5])
        np.testing.assert_allclose(target[:,1], [.1,.5/(1+2.2),0.,-.3/3,0.],atol=1e-12)
        np.testing.assert_allclose(target[:,0],[-.1,-.5*2.2/3.2,0.,.2,0.],atol=1e-12)
        np.testing.assert_allclose(np.abs(target).sum(axis=1),[.2,.5,0,.3,0],atol=1e-12)

    def test_intervals_missed_entry_delayed_exit_and_boundary(self):
        event=np.array([1,0,1,0,0,1,0,0,0,0],bool)
        active=np.array([1,0,1,1,0,1,1,0,0,0],bool)
        valid=np.array([0,1,1,1,0,1,1,1,1,1],bool)
        iv=filled_intervals(event,active,np.arange(1,11),valid,0,8,10)
        np.testing.assert_array_equal(iv,[[2,5,3],[5,7,6]])
        iv=filled_intervals(event,active,np.arange(1,11),valid,3,8,10)
        np.testing.assert_array_equal(iv,[[5,7,6]])

    def test_single_signal_net_replay_matches_reference(self):
        n=8
        price=np.column_stack(([100.,102,100,103,103,101,103,104],
                               [60.,65,63,64,65,58,61,62]))
        rate=np.zeros_like(price);rate[2,1]=.003;rate[4,0]=-.001
        seen=rate!=0;fresh=np.ones_like(seen);zero=np.zeros_like(seen)
        index=pd.date_range("2020-01-01",periods=n,freq="h",tz="UTC")
        settings=PerpetualSettings("unused")
        event=np.array([1,0,0,0,1,0,0,0],bool)
        active=np.array([1,1,1,0,1,1,1,1],bool)
        beta=np.full(n,1.3)
        for side in (-1,1):
            iv=filled_intervals(event,active,beta,np.ones(n,bool),0,n-2,n)
            target=aggregate_targets(n,[iv],[side],[1.])
            curve,rec=replay_asset(price,target,rate,seen,fresh,zero,[0,0],n,
                                    settings,index,["BTC","ALT"],"1h")
            ref,detail=replay_pairs(price,event[:,None],active[:,None],beta[:,None],rate,seen,fresh,
                                    side,1,settings.cost,settings.maintenance_fraction,close_before_boundary=True)
            np.testing.assert_allclose(curve,ref,rtol=1e-12,atol=1e-12)
            self.assertAlmostEqual(rec["ending_equity"],1+rec["gross_price_pnl"]-rec["trading_cost"]-rec["funding_paid"])
            self.assertEqual(rec["entries"],rec["exits"])
            self.assertEqual(rec["orders"],4)
            self.assertAlmostEqual(rec["trading_cost"],detail["trading_cost"])

    def test_no_turnover_without_target_change_and_funding_before_resize(self):
        n=7
        price=np.full((n,2),100.)
        iv=[np.array([[0,5,1.]]),np.array([[1,3,1.]])]
        target=aggregate_targets(n,iv,[1,1],[.5,.5])
        rates=np.zeros_like(price);rates[1,1]=.01
        settings=PerpetualSettings("unused")
        index=pd.date_range("2020-01-01",periods=n,freq="h",tz="UTC")
        eq,rec=replay_asset(price,target,rates,rates!=0,np.ones_like(price,bool),np.zeros_like(price,bool),[0,0],n,
                            settings,index,["BTC","ALT"],"1h")
        first_scale=1/(1+.5*settings.cost)
        self.assertAlmostEqual(rec["funding_paid"],.01*.25*first_scale)
        self.assertEqual(rec["orders"],4);self.assertEqual(rec["resizes"],2)
        self.assertEqual(eq[2],eq[1]);self.assertEqual(eq[4],eq[3])
        self.assertAlmostEqual(eq[-1],1-rec["trading_cost"]-rec["funding_paid"])
        # Exact cancellation does not execute or pay costs even when the
        # individual virtual signal states are active.
        cancel=aggregate_targets(n,[iv[0],iv[0]],[1,-1],[.5,.5])
        flat,details=replay_asset(price,cancel,rates,rates!=0,np.ones_like(price,bool),np.zeros_like(price,bool),[0,0],n,
                                 settings,index,["BTC","ALT"],"1h")
        np.testing.assert_array_equal(flat,np.ones(n))
        self.assertEqual(details["trading_cost"],0)
        missing=price.copy();missing[-2,1]=np.nan
        force=aggregate_targets(n,[np.array([[0,6,1.]])],[1],[1.])
        with self.assertRaisesRegex(ExecutionBlocked,"Cannot liquidate"):
            replay_asset(missing,force,rates,rates!=0,np.ones_like(price,bool),np.zeros_like(price,bool),[0,0],n,
                         settings,index,["BTC","ALT"],"1h")
        bad=np.ones_like(price,bool);bad[2,1]=False
        with self.assertRaisesRegex(ExecutionBlocked,"Missing funding coverage"):
            replay_asset(price,target,rates,rates!=0,bad,np.zeros_like(price,bool),[0,0],n,
                         settings,index,["BTC","ALT"],"1h")

    def test_asset_membership_frozen_and_new_listing_clock(self):
        data=synthetic(100);study=hourly_study(universe_size=1)
        universe=study.universe(data)
        flags=universe.reindex(data.index.normalize()).set_axis(data.index)
        panel=pd.concat({"close":data["close"],"quote_volume":data["quote_volume"],"universe_eligible":flags},axis=1)
        ledger=ResidualAssetPortfolios(study,PerpetualSettings("unused"))
        self.assertEqual(ledger.roster(panel),("ALT0",))
        self.assertFalse(study.universe(ledger.partition(panel,"ALT2")).ALT2.any())
        panel.loc[panel.index[:100],("close","ALT0")]=np.nan
        sub=ledger.selection_prefix(ledger.partition(panel,"ALT0"),"ALT0")
        self.assertEqual(sub.index[0],panel.index[100])

    def test_public_pipeline_independent_assets_then_allocate(self):
        study=hourly_study(beta_days=5,z_days=5,representations=("1h",),universe_days=3)
        data=synthetic(280)
        universe=study.universe(data)
        flags=universe.reindex(data.index.normalize()).set_axis(data.index)
        panel=pd.concat({"close":data["close"],"quote_volume":data["quote_volume"],"universe_eligible":flags},axis=1)
        cutoff=data.index[-1]
        class Loader:
            def load(self,source,end): return panel.loc[panel.index<end]
        p=replace(protocol("bullish"),initial_days=240,evaluation_days=35,n_boot=4999)
        dates=pd.date_range(panel.index[0].normalize(),panel.index[-1],freq="8h")
        q=pd.DataFrame([(s,t,8,0.) for s in panel["close"] for t in dates],
                       columns=["symbol","funding_time","interval_hours","rate"])
        ex=AssetPortfolioSleeves(ResidualAssetPortfolios(study,PerpetualSettings("unused")),{"synthetic":True})
        observed=set()
        def gates(panels,targets,plan,local,sparse=False):
            names={s for X in panels.values() for s in X.index.get_level_values("instrument").unique()}
            self.assertEqual(len(names),1)
            self.assertAlmostEqual(local.alpha,p.alpha/3)
            symbol=next(iter(names));observed.add(symbol)
            frame=mocked_family(panels,targets,plan,local,sparse,both=symbol=="ALT1")
            if symbol=="ALT2": frame["significant_positive"]=False
            return frame
        with tempfile.TemporaryDirectory() as d,patch("research.general.selection_pipeline.test_family",side_effect=gates),patch("research.general.perpetual_sleeves.read_funding",side_effect=lambda root,first,last,unit:q[q.funding_time.between(first,last)]):
            from research.general.runtime import runtime
            cache=Path(d)/"cache"
            with runtime(1,checkpoint_dir=cache):
                out=run_engine("test",plugin(study,Loader()),execution=ex,protocol=p,cutoff=cutoff,
                               instrument_kind="futures",output_dir=d)
            # Restart after a completed selection and execution. Every expensive
            # computation must be recovered using exact code/data/funding keys.
            with runtime(1,checkpoint_dir=cache),patch("research.general.asset_portfolios.select_fit",side_effect=AssertionError("selection repeated")),patch("research.general.asset_portfolios.fit_weights",side_effect=AssertionError("weights repeated")),patch("strategies.residual_asset_portfolio.replay_asset",side_effect=AssertionError("combined replay repeated")),patch("strategies.residual_asset_portfolio.replay_pairs_native",side_effect=AssertionError("standalone replay repeated")):
                resumed=run_engine("test",plugin(study,Loader()),execution=ex,protocol=p,cutoff=cutoff,
                                   instrument_kind="futures",output_dir=d)
            pd.testing.assert_frame_equal(pd.read_csv(out/"daily.csv"),pd.read_csv(resumed/"daily.csv"),rtol=1e-12,atol=1e-12)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["status"],"DEVELOPMENT_COMPLETE")
            self.assertEqual(observed,{"ALT0","ALT1","ALT2"})
            self.assertFalse(summary["holdout_evaluated"])
            self.assertEqual(summary["folds"][0]["asset_count_with_signals"],2)
            folder=out/"fold_01"
            self.assertEqual(json.loads((folder/"asset_family.json").read_text())["family_size"],3)
            report=json.loads((folder/"weight_fit"/"weights.json").read_text())
            self.assertEqual(report["asset_labels"],["ALT0","ALT1"])
            self.assertEqual(len(report["signal_weights"]["ALT0"]["weights"]),1)
            self.assertEqual(len(report["signal_weights"]["ALT1"]["weights"]),2)
            self.assertEqual(report["status"],"TRAINED")
            self.assertAlmostEqual(sum(report["weights"]),1)
            e=pd.read_csv(folder/"asset_evaluation_equal_daily_returns.csv",index_col=0)
            t=pd.read_csv(folder/"asset_evaluation_trained_daily_returns.csv",index_col=0)
            daily=pd.read_csv(folder/"evaluation_daily_returns.csv",index_col=0)
            np.testing.assert_allclose(daily["equal"],static_returns(e,[.5,.5]),atol=1e-12)
            np.testing.assert_allclose(daily["trained"],static_returns(t,report["weights"]),atol=1e-12)
            np.testing.assert_allclose(daily["strategy"],daily["equal"])
            self.assertTrue((folder/"assets/ALT1/evaluation_execution/combined_ledger_summary.json").is_file())
            self.assertFalse((folder/"assets/ALT2/evaluation_execution").exists())
            self.assertTrue((out/"equity.png").is_file())

if __name__=="__main__": unittest.main()
