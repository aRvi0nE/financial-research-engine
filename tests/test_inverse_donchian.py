"""Regression tests for the joint two-direction screen."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from research import predictive_power
from research.general.fixed_grid_screen import run_fixed_grid_screen
from research.general.spec import ParameterSweep
from research.market_clock import to_market_prices
from research.market_sampling import rank_market_sampling
from strategies.donchian_market import strategy, inverse_strategy

KEYS = ["representation", "lookback", "return_horizon_days"]
SCREEN_KEYS = ["representation", "parameter", "return_horizon_days"]

def ordered(table, keys=KEYS):
    return table.set_index(keys).sort_index()

class DirectionTest(unittest.TestCase):
    def test_exact_signal_inversion_and_frozen_grid(self):
        sizes={"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}
        original=strategy(1380,sizes)
        inverse=inverse_strategy(1380,sizes)
        self.assertEqual(original.sweeps,inverse.sweeps)
        self.assertEqual(original.frequencies,inverse.frequencies)
        idx=pd.date_range("2020-01-01",periods=8000,freq="15min",tz="UTC")
        rng=np.random.default_rng(42)
        close=pd.Series(100*np.exp(np.cumsum(rng.normal(0,.01,len(idx)))),index=idx)
        total=0
        for f in original.frequencies:
            for p in original.sweeps[0].values:
                allowed=original.parameter_allowed(f,p)
                self.assertEqual(allowed,inverse.parameter_allowed(f,p))
                total+=allowed
        self.assertEqual(total*4,1516)
        for p in original.sweeps[0].values:
            pd.testing.assert_series_equal(inverse.forecast(close,p),-original.forecast(close,p))
    
    def test_absolute_maxt_matches_explicit_doubled_family(self):
        rng=np.random.default_rng(12)
        times=pd.date_range("2020-01-01",periods=500,freq="6h",tz="UTC")
        d=pd.DataFrame({"timestamp":times,"close":100*np.exp(np.cumsum(rng.normal(.001,.02,len(times))))})
        X=pd.DataFrame(rng.choice([-1,1],(len(times)-20,3)),index=times[:-20],
                       columns=pd.MultiIndex.from_tuples([("a",str(i)) for i in range(3)]))
        kw=dict(horizons=(1,3),n_boot=499,random_state=42,return_events=True,right_closed_days=True)
        a,e=predictive_power.run_test(d,X,alternative="two-sided",**kw)
        inv,ei=predictive_power.run_test(d,-X,alternative="two-sided",**kw)
        self.assertTrue(e.equals(ei))
        a,inv=ordered(a),ordered(inv)
        np.testing.assert_allclose(a.difference_pct,-inv.difference_pct,atol=1e-12)
        np.testing.assert_allclose(a.bullish_mean_pct,inv.bearish_mean_pct,atol=1e-12)
        np.testing.assert_allclose(a.bearish_mean_pct,inv.bullish_mean_pct,atol=1e-12)
        np.testing.assert_array_equal(a.adjusted_p,inv.adjusted_p)
        self.assertEqual(a.attrs["family_p"],inv.attrs["family_p"])
        both=pd.concat([X,(-X).rename(columns={"a":"inverse"},level=0)],axis=1)
        reference,_=predictive_power.run_test(d,both,alternative="greater",**kw)
        reference=ordered(reference)
        for (_,param,h),row in a.iterrows():
            rep="a" if row.difference_pct>=0 else "inverse"
            self.assertEqual(row.adjusted_p,reference.loc[(rep,param,h),"adjusted_p"])
        self.assertEqual(a.attrs["family_p"],reference.attrs["family_p"])
        legacy,_=predictive_power.run_test(d,X,**kw)
        explicit,_=predictive_power.run_test(d,X,alternative="greater",**kw)
        pd.testing.assert_frame_equal(legacy,explicit)
        one=ordered(legacy)
        pos=one.difference_pct>=0
        self.assertTrue((a.adjusted_p[pos]>=one.adjusted_p[pos]).all())
        with self.assertRaises(ValueError):
            predictive_power.run_test(d,X,alternative="invalid",**kw)

    def test_screen_same_event_set_and_opposite_means(self):
        day=60
        n=day*500
        rng=np.random.default_rng(11)
        real=pd.date_range("2015-01-01",periods=n,freq="min",tz="UTC")
        real+=pd.to_timedelta(np.arange(n)//(day*3)*2,unit="D")
        raw=pd.DataFrame(dict(close=100*np.exp(np.cumsum(rng.normal(0,.006,n))),
                              volume=rng.integers(1,20,n)),index=real)
        data,real_clock=to_market_prices(raw,day)
        sizes={"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}
        common=dict(sweeps=(ParameterSweep("lookback",("12h","24h","48h"),(12,24,48)),),
                    frequencies=("1min","5min"))
        orig=replace(strategy(day,sizes),**common)
        inv=replace(inverse_strategy(day,sizes),**common)
        sampler=partial(rank_market_sampling,observations_per_day=day,
                        observations_per_bar=sizes,market_week_days=5,market_month_days=21)
        kw=dict(horizons=(1,3),calibration_fraction=.2,adaptive_days=30,
                cusum_span=20,cusum_threshold=.5,n_boot=99,random_state=42,
                alpha=.05,min_plateau=3,correlation_threshold=.8,sampler=sampler,real_clock=real_clock)
        with tempfile.TemporaryDirectory() as od:
            a,r,_=run_fixed_grid_screen(data,orig,Path(od)/"original",**kw)
            b,s,plateaus=run_fixed_grid_screen(data,inv,Path(od)/"inverse",alternative="two-sided",**kw)
            for field in ("observations","planned_comparisons","tested_comparisons",
                          "sampling","cusum_events","common_exact_endpoints","initialized_events"):
                self.assertEqual(a[field],b[field])
            self.assertEqual(b["status"],"TESTED")
            self.assertEqual(b["tested_comparisons"],12)
            self.assertFalse(b["holdout_evaluated"])
            self.assertEqual((Path(od)/"original/event_coverage.csv").read_bytes(),
                             (Path(od)/"inverse/event_coverage.csv").read_bytes())
            r,s=ordered(r,SCREEN_KEYS),ordered(s,SCREEN_KEYS)
            np.testing.assert_allclose(r.effect_pct,-s.effect_pct,atol=1e-12)
            np.testing.assert_allclose(r.bullish_mean_pct,s.bearish_mean_pct,atol=1e-12)
            np.testing.assert_array_equal(r.bullish_count,s.bearish_count)
            self.assertTrue((s.loc[s.eligible,"effect_pct"]>0).all())
            self.assertTrue((s.loc[s.significant_opposite,"effect_pct"]<0).all())
            self.assertEqual(b["significant_either_direction"],b["significant"]+b["significant_opposite"])
            for p in plateaus:
                self.assertTrue(s.loc[(p["representation"],p["candidate_id"],p["return_horizon_days"]),"eligible"])

if __name__=="__main__":
    unittest.main()
