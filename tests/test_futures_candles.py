import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from research.futures_candles import (
    active_quote_minutes, quote_covered_time_bars, coverage_by_year,
)
from research.general.signal_study import complete_time_bars, forward_returns


def sample(index):
    p=np.arange(len(index),dtype=float)+100
    return pd.DataFrame(dict(open=p,high=p+2,low=p-1,close=p+1),index=index)


class FuturesCandleTests(unittest.TestCase):
    def test_partial_and_unknown_gaps(self):
        idx=pd.date_range("2020-01-01 00:01",periods=15,freq="min",tz="UTC")
        original=sample(idx)
        # 00:05 bin has one quote-only minute, 00:10 an unknown minute,
        # 00:15 only quotes but no Last. Add a real end timestamp to
        # ensure an entirely quote-only bin is within the source bounds.
        minute=original.drop(idx[[1,6,10,11,12,13,14]])
        minute=pd.concat([minute,sample(pd.DatetimeIndex([idx[-1]+pd.Timedelta("5min")]))])
        quotes=idx[[1,10,11,12,13,14]]
        strict=complete_time_bars(minute,"5min")
        fixed=quote_covered_time_bars(minute,"5min",quotes=quotes)
        self.assertTrue(pd.isna(strict.loc[idx[4],"close"]))
        rows=original.iloc[:5].drop(idx[1])
        self.assertEqual(fixed.loc[idx[4],"open"],rows.open.iloc[0])
        self.assertEqual(fixed.loc[idx[4],"high"],rows.high.max())
        self.assertEqual(fixed.loc[idx[4],"low"],rows.low.min())
        self.assertEqual(fixed.loc[idx[4],"close"],rows.close.iloc[-1])
        self.assertTrue(pd.isna(fixed.loc[idx[9],"close"]))
        self.assertTrue(pd.isna(fixed.loc[idx[14],"close"]))
        one=quote_covered_time_bars(minute,"1min",quotes=quotes)
        self.assertTrue(pd.isna(one.loc[idx[1],"close"]))

    def test_missing_last_at_close_is_not_fabricated(self):
        idx=pd.date_range("2020-01-01 00:01",periods=10,freq="min",tz="UTC")
        data=sample(idx).drop(idx[4])
        bars=quote_covered_time_bars(data,"5min",quotes=idx[[4]])
        self.assertEqual(bars.loc[idx[4],"close"],data.loc[idx[3],"close"])
        self.assertNotIn(idx[4],data.index)
        target=forward_returns(data.close,idx[[3]],["1min"])
        self.assertTrue(pd.isna(target.iloc[0,0]))

    def test_prefix_and_equivalence_with_no_quotes(self):
        idx=pd.date_range("2020-01-01 00:01",periods=20,freq="min",tz="UTC")
        data=sample(idx).drop(idx[3])
        empty=idx[:0]
        pd.testing.assert_frame_equal(complete_time_bars(data,"5min"),
            quote_covered_time_bars(data,"5min",quotes=empty))
        all_bars=quote_covered_time_bars(data,"5min",quotes=idx)
        prefix=quote_covered_time_bars(data.iloc[:13],"5min",quotes=idx)
        pd.testing.assert_frame_equal(prefix,all_bars.loc[prefix.index])
        self.assertEqual(int(coverage_by_year(data,idx).quote_only_minutes.sum()),1)

    def test_frozen_roll_and_quote_validation(self):
        idx=pd.date_range("2020-01-01",periods=8,freq="min",tz="UTC")
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"summary.json").write_text(json.dumps(dict(first_contract="A",last_contract="B",
                roll_count=1,start=str(idx[0]),end=str(idx[-1]))))
            pd.DataFrame([dict(old_contract="A",new_contract="B",roll_timestamp=str(idx[3]))]).to_csv(
                root/"rolls.csv",index=False)
            def reader(root,kind,contract):
                close=np.ones(len(idx))*100
                if kind=="Ask":
                    close+=1
                    if contract=="A":
                        close[[2,4]]=99
                    else:
                        close[[3,5]]=99
                elif contract=="B":
                    # Missing matching bid at minute 6.
                    return pd.Series(close,index=idx).drop(idx[6])
                return pd.Series(close,index=idx)
            result=active_quote_minutes(root,root,idx[1],idx[6],reader=reader)
            # Old contract includes its roll minute, new starts afterward;
            # crossed/missing pairs and post-prefix observations excluded.
            self.assertTrue(result.equals(idx[[1,3,4]]))

    def test_original_and_quote_supported_strategy_clock(self):
        from strategies.intraday_trend_nasdaq import observe, NY, study_spec
        from functools import partial
        days=pd.bdate_range("2020-01-02",periods=60)
        opens=(days+pd.Timedelta(hours=9,minutes=30)).tz_localize(NY).tz_convert("UTC")
        closes=(days+pd.Timedelta(hours=16)).tz_localize(NY).tz_convert("UTC")
        schedule=pd.DataFrame(dict(market_open=opens,market_close=closes),index=days)
        idx=pd.date_range(opens[0]-pd.Timedelta("1d"),closes[-1],freq="1min")
        rng=np.random.default_rng(42)
        close=100*np.exp(np.cumsum(rng.normal(0,.0001,len(idx))))
        data=pd.DataFrame(dict(open=close,high=close*1.0001,low=close*.9999,close=close),index=idx)
        data=data.drop(idx[::2111])
        config={"max_history":{k:max(v) for k,v in study_spec().axes.items()}}
        strict=observe(data,"15min",config,schedule=schedule)
        fixed=observe(data,"15min",config,schedule=schedule,
            bar_builder=partial(quote_covered_time_bars,quotes=idx))
        self.assertTrue(strict.signals.index.isin(fixed.signals.index).all())
        self.assertGreater(len(fixed.signals),len(strict.signals))
        self.assertTrue(fixed.signals.index.isin(data.index).all())
        y=forward_returns(data.close,fixed.signals.index,["2h"],fixed.target_deadline)
        self.assertEqual(len(y),len(fixed.signals))


if __name__=="__main__":
    unittest.main()
