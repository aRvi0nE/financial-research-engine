"""Contract-life and funding-entry regression tests on synthetic panels."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
import numpy as np
import pandas as pd
from research.general.panel_data import ContractDelisting, tradeable_prices, MinuteParquetPanel, TradeableMinuteParquetPanel
from research.general.perpetual_sleeves import first_funding_indices,replay_pairs,funding_arrays
from research.general.pipeline import ExecutionBlocked
from strategies.btc_residual import execution_intents,ResidualPerpetualLedger,holding_samples
from test_multires_residual import fine_frame
from configs.btc_residual import STUDY
from research.general.perpetual_sleeves import PerpetualSettings
from types import SimpleNamespace


class AvailabilityTests(unittest.TestCase):
    def make_data(self):
        ix=pd.date_range("2020-01-01",periods=8,freq="5min",tz="UTC")
        p=pd.DataFrame({"BTCUSDT":100., "ALT":100.},index=ix)
        v=p.copy();v.iloc[2,1]=0.
        d=ContractDelisting("ALT",str(ix[3]),str(ix[6]),"synthetic")
        raw=pd.concat({"close":p,"quote_volume":v,
                       "universe_eligible":p[["ALT"]].notna()},axis=1)
        return raw,d

    def test_existing_cache_view_and_prefix(self):
        raw,d=self.make_data()
        snapshot=raw.copy(deep=True)
        with tempfile.TemporaryDirectory() as root:
            loader=TradeableMinuteParquetPanel(root,raw.index[0],root,frequency="5min",delistings=(d,))
            with patch.object(MinuteParquetPanel,"load",return_value=raw) as cached:
                cleaned=loader.load(root,raw.index[-1])
                cached.assert_called_once()
            self.assertTrue(cleaned["close","ALT"].iloc[[2,6,7]].isna().all())
            self.assertTrue(cleaned["close","BTCUSDT"].notna().all())
            pd.testing.assert_frame_equal(cleaned["quote_volume"],raw["quote_volume"])
            pd.testing.assert_frame_equal(cleaned["universe_eligible"],raw["universe_eligible"])
            pd.testing.assert_frame_equal(raw,snapshot)
            pd.testing.assert_frame_equal(cleaned.iloc[:5],tradeable_prices(raw.iloc[:5],(d,)))

    def test_native_lifecycle_even_on_coarse_signals(self):
        raw,d=self.make_data();ix=raw.index
        study=replace(STUDY,delistings=(d,))
        entries=np.ones(len(ix),bool);active=entries.copy()
        e,a=study.apply_lifecycle("ALT",ix,entries,active)
        self.assertTrue(e[:3].all());self.assertFalse(e[3:].any())
        self.assertTrue(a[:4].all());self.assertFalse(a[4:].any())
        events=np.zeros(len(ix),bool);events[1]=True
        # The first valid close strictly after notice is the exit.
        good=np.ones(len(ix),bool);good[4]=False
        self.assertEqual(holding_samples(events,a,good),([4],[True]))
        f=fine_frame(15); notice=f.index[3000];settle=f.index[3200]
        dl=ContractDelisting("ALT",str(notice),str(settle),"synthetic")
        study=replace(STUDY,universe_days=1,beta_days=1,z_days=1,delistings=(dl,))
        cleaned=tradeable_prices(f,(dl,))
        ev,held,beta=execution_intents(study,cleaned,"15min",{"z_threshold":.8,"lookback_bars":3},1,cleaned["close"],study.universe(cleaned))
        self.assertGreater(ev[:,0].sum(),0)
        self.assertFalse(ev[3000:,0].any())
        self.assertFalse(held[3001:,0].any())

    def test_late_funding_skips_then_trades(self):
        raw,_=self.make_data();ix=raw.index
        q=pd.DataFrame({"symbol":["BTCUSDT","ALT"],"funding_time":[ix[0],ix[2]+pd.Timedelta(milliseconds=1)],"interval_hours":[8,8],"rate":[.001,.001]})
        first=first_funding_indices(q,ix,["BTCUSDT","ALT","MISSING"])
        np.testing.assert_array_equal(first,[0,3,len(ix)])
        p=np.ones((8,2))*100
        event=np.zeros((8,1),bool);event[[1,4],0]=True
        active=np.ones_like(event)
        fresh=np.ones_like(p,bool);fresh[:3,1]=False
        _,report=replay_pairs(p,event,active,np.ones_like(event,float),np.zeros_like(p),np.zeros_like(p,bool),fresh,1,1,.001,.1,first_funding=first[:2])
        self.assertEqual(report["entries_skipped_before_funding_history"],1)
        self.assertEqual(report["entries"],1)
        self.assertEqual(report["exits"],1)
        # Later missing coverage on a held leg is never silently zeroed.
        fresh[5,1]=False
        with self.assertRaisesRegex(ExecutionBlocked,"Missing funding coverage"):
            replay_pairs(p,event,active,np.ones_like(event,float),np.zeros_like(p),np.zeros_like(p,bool),fresh,1,1,.001,.1,first_funding=first[:2])

    def test_zero_volume_is_never_fill_but_can_value_funding(self):
        p=np.ones((6,2))*100;p[2,1]=np.nan
        event=np.zeros((6,1),bool);event[0]=True
        active=np.ones_like(event);active[2:]=False
        rate=np.zeros_like(p);rate[2,1]=.01
        zero=np.zeros_like(p,bool);zero[2,1]=True
        args=(p,event,active,np.ones_like(event,float),rate,rate!=0,np.ones_like(p,bool),1,1,0.,.1)
        curve,report=replay_pairs(*args,zero_volume=zero)
        self.assertEqual(report["funding_stale_mark_events"],1)
        self.assertAlmostEqual(report["funding_paid"],.005)
        self.assertEqual(report["exits"],1)
        self.assertAlmostEqual(curve[-1],.995)
        with self.assertRaisesRegex(ExecutionBlocked,"Missing price at funding"):
            replay_pairs(*args)
        # A known settlement cannot be crossed with a held position.
        p[3:,1]=np.nan
        with self.assertRaisesRegex(ExecutionBlocked,"contract settlement"):
            replay_pairs(*args,zero_volume=zero,delisting_indices=[4])

    def test_missing_settlement_candle_uses_causal_mark_not_fill(self):
        # Reproduce the reported failure: actual 08:00 funding, no price
        # at settlement, a different next available trade close at 08:05.
        ix=pd.date_range("2022-04-01 07:50",periods=5,freq="5min",tz="UTC")
        p=np.array([[100.,100.],[100.,100.],[100.,np.nan],[100.,130.],[100.,130.]])
        event=np.zeros((5,1),bool);event[0]=True
        active=np.ones_like(event);active[2:]=False
        rate=np.zeros_like(p);rate[2,1]=.01
        fresh=np.ones_like(p,bool);zero=np.zeros_like(p,bool)
        args=(p,event,active,np.ones_like(event,float),rate,rate!=0,fresh,1,1,0.,.1)
        with self.assertRaisesRegex(ExecutionBlocked,"2022-04-01 08:00:00"):
            replay_pairs(*args,zero_volume=zero,symbols=["BTCUSDT","PEOPLEUSDT"],index=ix,frequency="5min")
        curve,report=replay_pairs(*args,zero_volume=zero,symbols=["BTCUSDT","PEOPLEUSDT"],
                                  index=ix,frequency="5min",allow_missing_funding_price_proxy=True)
        self.assertAlmostEqual(curve[2],.995)  # .5 gross alt notional * 1%
        self.assertAlmostEqual(curve[-1],1.145) # next trade close, not at funding
        self.assertEqual(report["entries"],1)
        self.assertEqual(report["exits"],1)
        self.assertEqual(report["funding_missing_candle_mark_events"],1)
        self.assertEqual(report["funding_missing_candle_marks_by_symbol"],{"PEOPLEUSDT":1})
        self.assertEqual(report["funding_stale_mark_max_minutes"],5)
        self.assertAlmostEqual(report["funding_stale_mark_abs_amount"],.005)
        # A true missing funding observation or unexitable position remains
        # blocked. Valuation permission is not a fabricated trade or rate.
        fresh[2,1]=False
        with self.assertRaisesRegex(ExecutionBlocked,"Missing funding coverage"):
            replay_pairs(*args,allow_missing_funding_price_proxy=True)
        fresh[2,1]=True;p[3:,1]=np.nan
        with self.assertRaisesRegex(ExecutionBlocked,"Cannot liquidate"):
            replay_pairs(*args,allow_missing_funding_price_proxy=True)

    def test_missing_both_legs_short_funding(self):
        p=np.array([[100.,100.],[np.nan,np.nan],[np.nan,120.],[110.,120.],[110.,120.]])
        event=np.zeros((5,1),bool);event[0]=True
        active=np.ones_like(event);active[1:]=False
        rate=np.zeros_like(p);rate[1]=[.02,.01]
        curve,report=replay_pairs(p,event,active,np.ones_like(event,float),rate,rate!=0,
                                  np.ones_like(p,bool),-1,1,0.,.1,frequency="5min",
                                  symbols=["BTCUSDT","ALT"],allow_missing_funding_price_proxy=True)
        self.assertAlmostEqual(curve[1],.995)
        self.assertAlmostEqual(curve[-1],.945) # short alt - .1, long BTC + .05
        self.assertEqual(report["funding_missing_candle_mark_events"],2)
        self.assertEqual(report["funding_missing_candle_marks_by_symbol"],{"BTCUSDT":1,"ALT":1})
        self.assertAlmostEqual(report["funding_stale_mark_abs_amount"],.015)

    def test_ledger_late_funding_and_public_delisting(self):
        f=fine_frame(15);notice=f.index[2800];settle=f.index[3000]
        dl=ContractDelisting("ALT",str(notice),str(settle),"synthetic")
        study=replace(STUDY,universe_days=1,beta_days=1,z_days=1,delistings=(dl,))
        cleaned=tradeable_prices(f,(dl,))
        start=pd.Timestamp("2020-01-08",tz="UTC");end=pd.Timestamp("2020-01-12",tz="UTC")
        times=pd.date_range(f.index[0].normalize(),end,freq="8h")
        q=pd.DataFrame([(s,t,8,.0001) for s in f["close"] for t in times if s!="OTHER" or t>=start+pd.Timedelta(days=1)],
                        columns=["symbol","funding_time","interval_hours","rate"])
        fit=SimpleNamespace(representatives=[("15min","x")],bank={"x":{"value":{"lookback_bars":3,"z_threshold":.8}}})
        with tempfile.TemporaryDirectory() as root,patch("research.general.perpetual_sleeves.read_funding",return_value=q):
            out=ResidualPerpetualLedger(study,PerpetualSettings("unused"),1)(cleaned,fit,start,end,root)
            self.assertEqual(len(out),4)
            self.assertTrue(np.isfinite(out.to_numpy()).all())
            import json
            report=json.loads((Path(root)/"ledger_summary.json").read_text())[0]
            self.assertGreater(report["entries"],0)
            self.assertGreater(report["entries_skipped_before_funding_history"],0)
            self.assertEqual(report["entries"],report["exits"])
