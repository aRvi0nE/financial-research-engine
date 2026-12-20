"""Tests for true sequence invariance and reusable market-time study."""
from functools import partial
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from research.market_clock import sequence_index,to_market_prices,ORIGIN
from research.market_sampling import rank_market_sampling
from research.general.fixed_grid_screen import run_fixed_grid_screen
from research.general.spec import StrategySpec,ParameterSweep
from strategies.donchian_market import strategy
from strategies.donchian import _donchian


class MarketTimeTest(unittest.TestCase):
    def test_exact_row_offsets_nq(self):
        day=1380
        idx=sequence_index(92*day+56,day)
        for h in (1,7,30,90):
            offset=h*day
            self.assertTrue((idx[:-offset]+pd.Timedelta(days=h)==idx[offset:]).all())
        # Exact right-closed session-equivalent boundaries.
        self.assertEqual(idx[day-1],ORIGIN+pd.Timedelta(days=1))
        self.assertEqual(idx[2*day-1],ORIGIN+pd.Timedelta(days=2))
        self.assertTrue(idx.equals(sequence_index(len(idx),day)))
        self.assertTrue(idx[:5000].equals(sequence_index(5000,day)))

    def test_no_calendar_dependency(self):
        d=1380
        n=4*d
        a=pd.date_range("2020-01-01",periods=n,freq="min",tz="UTC")
        b=a+pd.to_timedelta(np.arange(n)//100*3,unit="D")
        values=100+np.sin(np.arange(n)/9)
        x=pd.DataFrame(dict(close=values,volume=1),index=a)
        y=x.set_axis(b)
        px,real_x=to_market_prices(x,d)
        py,real_y=to_market_prices(y,d)
        pd.testing.assert_frame_equal(px,py)
        self.assertFalse(real_x.equals(real_y))
        f=_donchian(px.set_index("timestamp").close,"12h")
        self.assertTrue(f.equals(_donchian(py.set_index("timestamp").close,"12h")))

    def test_minimum_three_bars(self):
        sizes={"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}
        spec=strategy(1380,sizes)
        self.assertEqual(len(spec.sweeps[0].values),76)
        self.assertFalse(spec.parameter_allowed("4h","12h"))
        self.assertTrue(spec.parameter_allowed("4h","13h"))
        self.assertEqual(sum(spec.parameter_allowed(f,h) for f in spec.frequencies
                         for h in spec.sweeps[0].values)*4,1516)

    def test_sampler_exact_counts(self):
        d=1380
        n=100*d+30
        rng=np.random.default_rng(42)
        real=pd.date_range("2020-01-01",periods=n,freq="min",tz="UTC")
        x=pd.DataFrame(dict(close=100*np.exp(np.cumsum(rng.normal(0,.001,n))),
                            volume=rng.integers(1,20,n)),index=real)
        data,real_clock=to_market_prices(x,d)
        tab,bars=rank_market_sampling(data,frequencies=("1min","4h"),
             calibration_fraction=.2,adaptive_days=10,return_bars=True,
             observations_per_day=d,observations_per_bar={"1min":1,"4h":240},
             market_week_days=5,market_month_days=21)
        self.assertEqual(tab.attrs["calibration_rows"],20*d)
        self.assertEqual(tab.attrs["complete_history_rows"],100*d)
        self.assertEqual(len(bars["1min"]),80*d)
        r=tab[(tab.frequency=="4h")&(tab.method=="time")].iloc[0]
        self.assertEqual(r.bars, (100*d)//240-int(np.ceil(20*d/240)))
        # Count representation closes at actual sequence rows.
        for series in bars.values():
            self.assertTrue(series.index.isin(pd.DatetimeIndex(data.timestamp)).all())

    def test_end_to_end_and_real_clock(self):
        # Small configurable market, arbitrary calendar gaps, nontrivial signal.
        d=60; n=d*500
        rng=np.random.default_rng(11)
        real=pd.date_range("2015-01-01",periods=n,freq="min",tz="UTC")
        real+=pd.to_timedelta(np.arange(n)//(d*3)*2,unit="D")
        x=pd.DataFrame(dict(close=100*np.exp(np.cumsum(rng.normal(0,.006,n))),
                            volume=rng.integers(1,20,n)),index=real)
        data,real_clock=to_market_prices(x,d)
        spec=StrategySpec("market-test",_donchian,
            (ParameterSweep("lookback",("12h","24h","48h"),(12,24,48)),),
            frequencies=("1min","5min"))
        sampler=partial(rank_market_sampling,observations_per_day=d,
                    observations_per_bar={"1min":1,"5min":5},
                    market_week_days=5,market_month_days=21)
        with tempfile.TemporaryDirectory() as od:
            info,result,_=run_fixed_grid_screen(data,spec,od,horizons=(1,3),
                calibration_fraction=.2,adaptive_days=30,cusum_span=20,cusum_threshold=.5,
                n_boot=99,random_state=42,alpha=.05,min_plateau=3,correlation_threshold=.8,
                sampler=sampler,real_clock=real_clock)
            self.assertEqual(info["status"],"TESTED")
            self.assertEqual(info["tested_comparisons"],12)
            self.assertEqual(info["day_unit"],"market_day_equivalent")
            self.assertFalse(info["holdout_evaluated"])
            audit=pd.read_csv(Path(od)/"event_coverage.csv")
            rows=audit.source_row.to_numpy()
            np.testing.assert_array_equal(audit["exact_1d"],rows+d<=n)
            np.testing.assert_array_equal(audit["exact_3d"],rows+3*d<=n)
            self.assertEqual(int(audit.common.sum()),info["observations"])
            self.assertTrue(pd.DatetimeIndex(pd.to_datetime(audit.source_timestamp,utc=True)).equals(real[rows-1]))
            self.assertTrue((result.bullish_count+result.bearish_count==info["observations"]).all())


if __name__=="__main__":
    unittest.main()
