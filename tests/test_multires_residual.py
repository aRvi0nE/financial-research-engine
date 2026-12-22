"""Multiresolution clocks, causal universe, spill parity, and execution."""
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from configs.btc_residual import STUDY,LOADER,CONFIGS
from research.general.panel_data import MinuteParquetPanel,UniverseScreen
from research.general.panel_observations import assemble
from research.general.perpetual_sleeves import funding_arrays,PerpetualSettings
from research.general.selection_pipeline import make_adapter,select_fit
from strategies.btc_residual import ResidualStudy,ResidualPerpetualLedger,execution_intents
from test_residual_tracks import plugin
from test_btc_residual import hourly_study
from test_holding_horizons import protocol


def fine_frame(days=60):
    rng=np.random.default_rng(42)
    ix=pd.date_range("2020-01-01 00:05",periods=days*288,freq="5min",tz="UTC")
    market=rng.normal(0,.002,len(ix))
    close=pd.DataFrame({"BTCUSDT":100*np.exp(np.cumsum(market)),
        "ALT":100*np.exp(np.cumsum(.9*market+rng.normal(0,.003,len(ix)))),
        "OTHER":100*np.exp(np.cumsum(.8*market+rng.normal(0,.004,len(ix))))},index=ix)
    volume=pd.DataFrame(1e6,index=ix,columns=close.columns)
    volume["OTHER"]*=.5
    return pd.concat({"close":close,"quote_volume":volume},axis=1)


class MultiresTests(unittest.TestCase):
    def test_explicit_config_and_axes(self):
        self.assertEqual(STUDY.representations,("5min","15min","30min","1h","4h","1d"))
        self.assertEqual(STUDY.base_frequency,LOADER.frequency)
        self.assertEqual(LOADER.screen,STUDY.screen)
        self.assertEqual(len(STUDY.axes["lookback_bars"])*len(STUDY.axes["z_threshold"])*len(STUDY.representations),96)
        custom=replace(STUDY,lookback_bars=(2,6,12),z_thresholds=(.8,1.3,2.4))
        self.assertEqual(custom.axes,{"lookback_bars":(2,6,12),"z_threshold":(.8,1.3,2.4)})
        for side in CONFIGS:
            self.assertEqual(CONFIGS[side]["cutoff"],"2025-07-03T00:00:00Z")
            self.assertEqual(CONFIGS[side]["protocol"].block_days,84)
            self.assertEqual(CONFIGS[side]["strategy"].identity["base_frequency"],"5min")
        with self.assertRaises(ValueError): replace(STUDY,base_frequency="15min")
        with self.assertRaises(ValueError): replace(STUDY,representations=("7min",))

    def test_complete_candles_and_hourly_parity(self):
        f=fine_frame()
        f.loc[f.index[1200],("close","ALT")]=np.nan
        f.loc[f.index[1200],("quote_volume","ALT")]=np.nan
        fine=replace(STUDY,beta_days=2,z_days=2,universe_days=3)
        pc=f["close"].resample("1h",closed="right",label="right")
        vc=f["quote_volume"].resample("1h",closed="right",label="right")
        hourly=pd.concat({"close":pc.last().where(pc.count()==12),
                           "quote_volume":vc.sum(min_count=12).where(vc.count()==12)},axis=1)
        old=hourly_study(beta_days=2,z_days=2,universe_days=3)
        pd.testing.assert_frame_equal(fine.universe(f),old.universe(hourly))
        params={"x":{"lookback_bars":3,"z_threshold":1.}}
        for r in ("1h","4h"):
            pd.testing.assert_frame_equal(fine.prices(f,r),old.prices(hourly,r))
            a,b=fine.observe(f,r,params,("4h",))
            x,y=old.observe(hourly,r,params,("4h",))
            pd.testing.assert_frame_equal(a,x,check_exact=True)
            pd.testing.assert_frame_equal(b,y,check_exact=True)
        for r in fine.representations:
            h=str(pd.Timedelta(r)*2)
            a,b=fine.observe(f,r,params,(h,))
            self.assertGreater(len(a),0,r)
            self.assertTrue(a.index.get_level_values("timestamp").isin(f.index).all())
            self.assertLessEqual(a.index.get_level_values("timestamp")[-1]+pd.Timedelta(h),f.index[-1])
            self.assertTrue(b.notna().all().all())

    def test_causal_daily_screen_membership(self):
        f=fine_frame(12)
        study=replace(STUDY,universe_days=2,universe_size=1)
        f.loc[f.index>=pd.Timestamp("2020-01-06",tz="UTC"),("quote_volume","OTHER")]=1e8
        rank=study.universe(f)
        early=f.loc[f.index<pd.Timestamp("2020-01-06",tz="UTC")]
        pd.testing.assert_frame_equal(study.universe(early),rank.loc[:early.index[-1].normalize()])
        eligible=rank.reindex(f.index.normalize()).set_axis(f.index)
        panel=pd.concat({"close":f["close"],"quote_volume":f["quote_volume"],"universe_eligible":eligible},axis=1)
        pd.testing.assert_frame_equal(study.universe(panel),rank)
        pd.testing.assert_frame_equal(study.universe(panel.loc[:early.index[-1]]),study.universe(early))
        self.assertTrue(rank["ALT"].any());self.assertTrue(rank["OTHER"].any())
        self.assertTrue((rank.sum(axis=1)<=1).all())

    def test_spilled_observations_exactly_match_memory(self):
        times=pd.date_range("2020-01-01",periods=5,freq="5min",tz="UTC")
        parts=[("Z",np.array([[1,np.nan],[0,-1],[1,0]],np.float32),np.array([[.1,.2],[.3,.4],[.5,.6]]),times[[0,2,4]]),
               None,("A",np.array([[-1,np.nan],[0,1],[0,0]],np.float32),np.array([[.6,.5],[.4,.3],[.2,.1]]),times[[0,1,4]])]
        x,y=assemble(iter(parts),["a","b"],["5min","10min"],spill=False)
        xx,yy=assemble(iter(parts),["a","b"],["5min","10min"],spill=True)
        pd.testing.assert_frame_equal(x,xx,check_exact=True)
        pd.testing.assert_frame_equal(y,yy,check_exact=True)

    def test_duration_units_and_fill_delay(self):
        f=fine_frame(15)
        study=replace(STUDY,universe_days=1,beta_days=1,z_days=1)
        config={"x":{"lookback_bars":3,"z_threshold":1.}}
        # Test that duration counts from native bars are converted to hours,
        # not mistaken for one-hour durations by the horizon planner.
        def counts(_self,job):
            return {("x",s):([12,3],[True,False]) for s in (-1,1)}
        with patch.object(ResidualStudy,"_holding_symbol",counts):
            values=study.holding_durations(f,"15min",config)
            self.assertEqual(values["x",1][0],[1.,.25,1.,.25])
        # Every eligible actual entry intent occurs exactly one native step
        # after its source representation close.
        prices=f["close"];universe=study.universe(f)
        ev,active,beta=execution_intents(study,f,"15min",config["x"],1,prices,universe)
        self.assertGreater(ev.sum(),0)
        t=prices.index[np.flatnonzero(ev.any(axis=1))]
        self.assertTrue(((t-pd.Timedelta("5min")).minute%15==0).all())
        self.assertTrue(np.isfinite(beta[ev]).all())
        self.assertTrue(active[ev].all())

    def test_funding_alignment_on_native_grid(self):
        ix=pd.date_range("2020-01-01",periods=289,freq="5min",tz="UTC")
        q=pd.DataFrame({"symbol":"BTCUSDT","funding_time":[ix[0],ix[96]+pd.Timedelta(seconds=1),ix[192],ix[288]],
                        "interval_hours":8,"rate":[0.,.01,.02,0.]})
        rate,seen,fresh=funding_arrays(q,ix,["BTCUSDT"],frequency="5min")
        self.assertFalse(seen[96,0]);self.assertTrue(seen[97,0]);self.assertEqual(rate[97,0],.01)
        self.assertTrue(fresh.all())

    def test_subhour_ledger(self):
        f=fine_frame(15)
        study=replace(STUDY,universe_days=1,beta_days=1,z_days=1)
        fit=SimpleNamespace(representatives=[("15min","x")],
            bank={"x":{"value":{"lookback_bars":3,"z_threshold":1.}}})
        start=pd.Timestamp("2020-01-08",tz="UTC")
        end=pd.Timestamp("2020-01-11",tz="UTC")
        times=pd.date_range(f.index[0].normalize(),end,freq="8h")
        q=pd.DataFrame([(s,t,8,0.) for s in f["close"] for t in times],
                       columns=["symbol","funding_time","interval_hours","rate"])
        ledger=ResidualPerpetualLedger(study,PerpetualSettings("unused"),1)
        with tempfile.TemporaryDirectory() as d,patch("research.general.perpetual_sleeves.read_funding",return_value=q):
            result=ledger(f,fit,start,end,d)
            self.assertEqual(len(result),3)
            self.assertTrue(np.isfinite(result.to_numpy()).all())
            import json
            report=json.loads((Path(d)/"ledger_summary.json").read_text())[0]
            self.assertGreater(report["entries"],0)
            self.assertEqual(report["entries"],report["exits"])

    def test_multires_inference_and_horizon_locality(self):
        # Small synthetic protocol with unchanged orchestration and multiple
        # candle sizes. No claim of market significance.
        f=fine_frame(300)
        study=replace(STUDY,representations=("30min","1h"),universe_days=2,beta_days=2,z_days=3,
                      lookback_bars=(2,4,8),z_thresholds=(.8,1.6,2.4))
        p=replace(protocol("bullish"),block_days=2)
        with tempfile.TemporaryDirectory() as d:
            fit=select_fit(f,make_adapter(plugin(study),p),p,Path(d))
            import json
            plan=json.loads((Path(d)/"horizon_plan.json").read_text())
            self.assertIn("30min",plan["joint_horizons"])
            self.assertGreater(fit.summary["discovery_family"]["tested_comparisons"],0,fit.summary)
            table=pd.read_csv(Path(d)/"discovery.csv")
            for r,g in table.groupby("representation"):
                self.assertEqual(set(g.future_window),set(plan["joint_horizons"][r]))
                self.assertTrue(all(pd.Timedelta(h)%pd.Timedelta(r)==pd.Timedelta(0) for h in g.future_window))

    def test_parquet_screen_and_cutoff(self):
        try: import pyarrow
        except ImportError: self.skipTest("pyarrow unavailable")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"raw";root.mkdir()
            t=pd.date_range("2020-01-01",periods=3*1440,freq="min",tz="UTC")
            q=pd.concat([pd.DataFrame({"symbol":s,"open_time":t,"close":np.arange(len(t))+100.,
                       "quote_volume":v}) for s,v in (("BTCUSDT",1.),("ALT",2.),("OTHER",1.))],ignore_index=True)
            q=q.loc[~((q.symbol=="ALT")&(q.open_time==t[1500]))].sort_values("open_time")
            q.iloc[:4000].to_parquet(root/"a.parquet",index=False);q.iloc[4000:].to_parquet(root/"b.parquet",index=False)
            screen=UniverseScreen("BTCUSDT",1,1,.85)
            loader=MinuteParquetPanel(root,t[0],Path(d)/"cache",frequency="5min",screen=screen)
            boundary=pd.Timestamp("2020-01-03T00:05Z")
            data=loader.load(root,boundary)
            self.assertEqual(len(data),576);self.assertLess(data.index[-1],boundary)
            self.assertEqual(list(data["close"]),["ALT","BTCUSDT"])
            self.assertTrue(np.isnan(data.loc[t[1505],("close","ALT")]))
            self.assertEqual(data.loc[t[1505],("close","BTCUSDT")],1604.)
            self.assertFalse(screen.membership(data).iloc[0,0])
            self.assertTrue(screen.membership(data).iloc[1,0])
            pd.testing.assert_frame_equal(data,loader.load(root,boundary))
