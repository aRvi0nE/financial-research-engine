"""Small deterministic tests: run from the project root using unittest discovery."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from research import sampling
from research.general.spec import StrategySpec, ParameterSweep
from research.general import ResearchProtocol
from research.general.pipeline import load_development
from current_helpers import screen
from strategies.donchian import _donchian
from strategies.donchian_nasdaq import strategy
from research.futures_candles import quote_covered_time_bars

def completed_closes(x,freq,quotes):
    return x.close if freq=="1min" else quote_covered_time_bars(x,freq,quotes=quotes).close.dropna()


def synthetic():
    t=pd.date_range("2020-01-01","2021-03-01",freq="30min",tz="UTC")
    rng=np.random.default_rng(42)
    p=100*np.exp(np.cumsum(rng.normal(0,.002,len(t))))
    return pd.DataFrame(dict(timestamp=t,close=p,volume=rng.integers(1,20,len(t))))


class StudyTest(unittest.TestCase):
    def test_strategy_identity(self):
        spec=strategy()
        self.assertEqual(spec.frequencies,("1min","5min","15min","1h","4h"))
        self.assertEqual(len(spec.sweeps[0].values),76)
        self.assertEqual(spec.sweeps[0].values[0],"12h")
        self.assertEqual(spec.sweeps[0].values[-1],"8760h")
        self.assertIs(spec.forecast,_donchian)

    def test_coverage_and_no_future(self):
        t=pd.date_range("2020-01-01 00:01",periods=10,freq="min",tz="UTC")
        x=pd.DataFrame(dict(close=[100,101,103,105,107,108,109]),index=t[[0,1,3,5,7,8,9]])
        quotes=t[[2,4,6]]
        out=completed_closes(x,"5min",quotes=quotes)
        self.assertEqual(out.tolist(),[103,109])
        self.assertEqual(list(out.index),[t[4],t[9]])
        partial=completed_closes(x.loc[:t[7]],"5min",quotes=quotes)
        self.assertEqual(partial.tolist(),[103])
        missing=completed_closes(x,"5min",quotes=quotes[[0,2]])
        self.assertEqual(missing.tolist(),[109])
        self.assertEqual(len(completed_closes(x,"1min",quotes=quotes)),len(x))

    def test_sampler_callback_reference_count(self):
        d=synthetic()
        recorded=[]
        original=sampling._adaptive_thresholds
        def cb(history,frequency):
            series=sampling._time_bars(history,frequency)
            # Deterministically remove every second bin (all retained bars
            # are valid, chronological, known closes).
            return series.iloc[::2]
        def spy(activity,count,method):
            recorded.append((activity.copy(),count.copy(),method))
            return original(activity,count,method)
        sampling._adaptive_thresholds=spy
        try:
            tab,bars=sampling.rank_sampling(d,frequencies=("1h",),return_bars=True,time_builder=cb)
        finally:
            sampling._adaptive_thresholds=original
        self.assertTrue(recorded)
        start=pd.Timestamp(tab.attrs["calibration_start"])
        end=pd.Timestamp(tab.attrs["evaluation_end"])
        x=d.set_index("timestamp")
        x=x.loc[(x.index>start)&(x.index<=end)]
        valid=cb(x,"1h")
        days=int((end-start)/pd.Timedelta(days=1))
        expected=np.bincount(sampling._daily_ids(valid.index,start),minlength=days)
        np.testing.assert_allclose(recorded[0][1],sampling._rolling_previous_sum(expected,30),equal_nan=True)
        self.assertTrue(tab.selected.any())

    def test_frozen_prefix(self):
        t=pd.date_range("2021-01-01",periods=5,freq="min",tz="UTC")
        with tempfile.TemporaryDirectory() as dir:
            file=Path(dir)/"input.csv"
            pd.DataFrame(dict(timestamp=t,close=[1,2,3,float("nan"),-3],volume=1)).to_csv(file,index=False)
            x,_=load_development(file,t[3])
            self.assertEqual(x.close.tolist(),[1,2,3])
            self.assertTrue((x.index<t[3]).all())

    def test_generic_screen_and_exact_labels(self):
        d=synthetic().set_index("timestamp")
        spec=StrategySpec("test",_donchian,
            (ParameterSweep("lookback",("12h","24h","48h"),(12,24,48),
             coordinate_to_value=lambda x:f"{x:g}h"),),frequencies=("1h","4h"))
        p=ResearchProtocol(("1d","3d"),cusum_span=20,cusum_threshold=.5,n_boot=99)
        with tempfile.TemporaryDirectory() as dir:
            X,Y,result=screen(d,spec,p,dir)
            self.assertEqual(result.attrs["tested_comparisons"],12)
            self.assertEqual(p.block_days,6)
            self.assertEqual(set(result.future_window),{"1d","3d"})
            for r,y in Y.items():
                self.assertGreater(len(y),0)
                for h in y:
                    np.testing.assert_allclose(y[h],d.close.reindex(y.index+pd.Timedelta(h)).to_numpy()/d.close.reindex(y.index).to_numpy()-1)
            self.assertTrue(result.adjusted_p.between(0,1).all())


if __name__=="__main__":
    unittest.main()
