"""Regression tests for the joint two-direction screen."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from research.general import ResearchProtocol, ResearchClock
from research.general.inference import test_family
from research.general.selection_pipeline import target_returns
from current_helpers import screen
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
        close=pd.Series(100*np.exp(np.cumsum(rng.normal(.001,.02,len(times)))),index=times)
        X=pd.DataFrame(rng.choice([-1,1],(len(times)-20,3)),index=times[:-20],columns=list("abc"))
        p=ResearchProtocol(("1d","3d"),block_days=6,n_boot=499,alternative="two-sided")
        Y=target_returns(close,X.index,p.horizons,p)
        plan=[("a",c,h) for c in X for h in p.horizons]
        a=test_family({"a":X},{"a":Y},plan,p)
        inv=test_family({"a":-X},{"a":Y},plan,p)
        np.testing.assert_allclose(a.effect_pct,-inv.effect_pct,atol=1e-12)
        np.testing.assert_allclose(a.bullish_mean_pct,inv.bearish_mean_pct,atol=1e-12)
        np.testing.assert_array_equal(a.adjusted_p,inv.adjusted_p)
        self.assertEqual(a.attrs["family_p"],inv.attrs["family_p"])
        both=test_family({"a":X,"inverse":-X},{"a":Y,"inverse":Y},
            plan+[("inverse",c,h) for c in X for h in p.horizons],replace(p,alternative="greater"))
        by=both.set_index(["representation","candidate_id","future_window"])
        for row in a.itertuples():
            rep="a" if row.effect_pct>=0 else "inverse"
            self.assertEqual(row.adjusted_p,by.loc[(rep,row.candidate_id,row.future_window),"adjusted_p"])
        self.assertEqual(a.attrs["family_p"],both.attrs["family_p"])
        one=test_family({"a":X},{"a":Y},plan,replace(p,alternative="greater"))
        pos=a.effect_pct>=0
        self.assertTrue((a.adjusted_p[pos]>=one.adjusted_p[pos]).all())
        with self.assertRaises(ValueError): replace(p,alternative="invalid")

    def test_screen_same_event_set_and_opposite_means(self):
        day=60; n=day*500
        rng=np.random.default_rng(11)
        real=pd.date_range("2015-01-01",periods=n,freq="min",tz="UTC")
        real+=pd.to_timedelta(np.arange(n)//(day*3)*2,unit="D")
        raw=pd.DataFrame(dict(close=100*np.exp(np.cumsum(rng.normal(0,.006,n))),
                              volume=rng.integers(1,20,n)),index=real)
        data,real_clock=to_market_prices(raw,day); data=data.set_index("timestamp")
        sizes={"1min":1,"5min":5}
        common=dict(sweeps=(ParameterSweep("lookback",("12h","24h","48h"),(12,24,48),
                 coordinate_to_value=lambda x:f"{x:g}h"),),frequencies=tuple(sizes))
        orig=replace(strategy(day,{"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}),**common)
        inv=replace(inverse_strategy(day,{"1min":1,"5min":5,"15min":15,"1h":60,"4h":240}),**common)
        p=ResearchProtocol(("1d","3d"),clock=ResearchClock(day,sizes,252),
             initial_days=100,evaluation_days=20,cusum_span=20,cusum_threshold=.5,n_boot=99)
        with tempfile.TemporaryDirectory() as od:
            a,y,r=screen(data,orig,p,Path(od)/"original")
            b,z,s=screen(data,inv,replace(p,alternative="two-sided"),Path(od)/"inverse")
            for rep in a:
                pd.testing.assert_frame_equal(a[rep],-b[rep])
                pd.testing.assert_frame_equal(y[rep],z[rep])
            self.assertEqual(r.attrs["tested_comparisons"],12)
            self.assertEqual(s.attrs["tested_comparisons"],12)
            np.testing.assert_allclose(r.effect_pct,-s.effect_pct,atol=1e-12)
            np.testing.assert_allclose(r.bullish_mean_pct,s.bearish_mean_pct,atol=1e-12)
            np.testing.assert_array_equal(r.bullish_count,s.bearish_count)
            self.assertTrue((s.loc[s.significant_positive,"effect_pct"]>0).all())

if __name__=="__main__":
    unittest.main()
