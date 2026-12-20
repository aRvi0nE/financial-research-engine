"""Regression tests: python -m unittest discover -s tests -p test_parameter_refinement.py"""
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd

from research.general.parameter_refinement import (
    AxisRefinement, RefinementSpec, coarse_configs, refined_axis, full_axes,
    neighborhood_plan, maximal_refined_boxes, combine_null_max, run_refined_study,
)
from research.general.signal_study import (
    StudySpec, SignalPanel, directional_tests, maximal_boxes,
)


def observations(minute, representation, configs):
    obs=minute.iloc[::2]
    s=np.where(obs.open>obs.close,1,-1)
    return SignalPanel(pd.DataFrame({c:s for c in configs},index=obs.index))


def synthetic():
    rng=np.random.default_rng(42)
    dates=pd.date_range("2020-01-01",periods=720,freq="D",tz="UTC")
    times=dates.repeat(2)+pd.to_timedelta(np.tile([0,1],len(dates)),unit="min")
    s=rng.choice([-1,1],len(dates))
    ret=s*.003+rng.normal(0,.001,len(dates))
    close=np.ones(len(times))*100
    close[1::2]*=1+ret
    op=close.copy(); op[::2]+=.01*s
    return pd.DataFrame(dict(open=op,close=close),index=times)


def spec():
    return StudySpec("synthetic",("1min","5min"),{"x":(1.,2.,3.),"y":(1.,2.,3.)},
                     ("1min",),10,observations,n_boot=199)


class RefinementTests(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(refined_axis((1.,2.,3.),AxisRefinement()),(1.,1.2,1.4,1.6,1.8,2.,2.2,2.4,2.6,2.8,3.))
        self.assertEqual(refined_axis((7,10,14),AxisRefinement(integer=True)),tuple(range(7,15)))
        self.assertEqual(refined_axis((1,100),AxisRefinement(subdivisions=2,scale="log")),(1.,10.,100.))
        from strategies.intraday_trend_nasdaq import study_spec,refinement_spec
        axes=full_axes(study_spec(),refinement_spec())
        self.assertEqual(tuple(map(len,axes.values())),(21,21,18))

    def test_neighborhood(self):
        st=spec(); ref=RefinementSpec({k:AxisRefinement(subdivisions=2) for k in st.axes})
        coarse=coarse_configs(st)
        d=pd.DataFrame([dict(representation="1min",future_window="1min",candidate_id="p000",significant_positive=True),
                        dict(representation="1min",future_window="1min",candidate_id="p004",significant_positive=True),
                        dict(representation="5min",future_window="1min",candidate_id="p008",significant_positive=False)])
        axes,bank,plan=neighborhood_plan(st,ref,d,coarse)
        self.assertEqual(list(plan),[("1min","1min")])
        self.assertEqual(len(bank),25)
        self.assertEqual(len(set(plan[("1min","1min")])),25)
        self.assertEqual(bank["p008"],coarse["p008"])
        _,bank,plan=neighborhood_plan(st,ref,d.iloc[:1],coarse)
        self.assertEqual(len(bank),9)
        self.assertEqual(set(c["x"] for c in bank.values()),{1,1.5,2})

    def test_maximal_boxes(self):
        rng=np.random.default_rng(12)
        for dims in (1,2,3):
            for _ in range(35):
                m=rng.random((5,)*dims)<rng.uniform(.5,1.)
                old=maximal_boxes(m,2)
                new=maximal_refined_boxes(m,[np.arange(5)]*dims,[0]*dims,2)
                self.assertEqual(set(old),set(new))
        m=np.ones((3,4),bool)
        self.assertEqual(maximal_refined_boxes(m,[np.array([0,.1,.2]),np.arange(4)],
                                              [.4,.4],3),[])

    def test_joint_bootstrap_batches(self):
        rng=np.random.default_rng(8)
        index=pd.date_range("2020-01-01",periods=120,freq="D",tz="UTC")
        first=pd.DataFrame(rng.choice([-1,0,1],(120,5)),index=index,columns=list("abcde"))
        second=first.iloc[10:-10].rename(columns=str.upper)
        target=pd.DataFrame(rng.normal(size=(120,2))*.01,index=index,columns=["1min","2min"])
        target.iloc[::7,1]=np.nan
        p={"a":SignalPanel(first),"b":SignalPanel(second)}
        y={"a":target,"b":target.loc[second.index]}
        st=spec(); args=dict(block_days=st.block_days,n_boot=st.n_boot,seed=st.seed,alpha=st.alpha,
                             calendar_bounds=(index[0],index[-1]))
        whole=directional_tests(p,y,**args)
        tables=[]; maxima=[]
        for r in p:
            for h in y[r]:
                for ids in np.array_split(p[r].signals.columns.to_numpy(),2):
                    t=directional_tests({r:SignalPanel(p[r].signals[list(ids)])},{r:y[r][[h]]},
                                        **args,return_null_max=True)
                    maxima.append(t.attrs.pop("null_max")); t.attrs.clear(); tables.append(t)
        batched=combine_null_max(tables,maxima,st)
        keys=["representation","future_window","candidate_id"]
        pd.testing.assert_frame_equal(whole.sort_values(keys).reset_index(drop=True),
                                      batched.sort_values(keys).reset_index(drop=True),
                                      check_exact=False,rtol=1e-10,atol=1e-12)

    def test_nq_provider_clock(self):
        from strategies.intraday_trend_nasdaq import (
            observe,study_spec,refinement_spec,NY,
        )
        st=study_spec(); coarse=coarse_configs(st)
        axes=full_axes(st,refinement_spec())
        days=pd.bdate_range("2020-01-02",periods=60)
        opens=(days+pd.Timedelta(hours=9,minutes=30)).tz_localize(NY).tz_convert("UTC")
        closes=(days+pd.Timedelta(hours=16)).tz_localize(NY).tz_convert("UTC")
        schedule=pd.DataFrame(dict(market_open=opens,market_close=closes),index=days)
        idx=pd.date_range(opens[0]-pd.Timedelta("1d"),closes[-1],freq="1min")
        rng=np.random.default_rng(42)
        close=100*np.exp(np.cumsum(rng.normal(0,.0001,len(idx))))
        minute=pd.DataFrame(dict(open=close,high=close*1.0001,low=close*.9999,close=close),index=idx)
        # Intentional missing bars: fine candidates must not change eligibility.
        minute=minute.drop(idx[::2111])
        tiny={**coarse,"fine":dict(speed=axes["speed"][8],er_threshold=.36,noise_sessions=17)}
        for r in st.representations:
            a=observe(minute,r,coarse,schedule=schedule)
            b=observe(minute,r,tiny,schedule=schedule)
            self.assertTrue(a.target_deadline.equals(b.target_deadline))
            pd.testing.assert_frame_equal(a.signals,b.signals[list(coarse)])

    def test_end_to_end_and_no_seeds(self):
        st=spec()
        ref=RefinementSpec({k:AxisRefinement(subdivisions=2) for k in st.axes},batch_size=7)
        data=synthetic()
        with tempfile.TemporaryDirectory() as d:
            out,disc,tests,plateaus,axes=run_refined_study(data,st,ref,output_dir=d)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["discovery_significant"],18)
            self.assertEqual(summary["planned_refinement_comparisons"],50)
            self.assertEqual(summary["confirmation_significant"],50)
            self.assertEqual(summary["plateaus"],2)
            self.assertEqual(summary["representatives"],1)
            self.assertEqual(summary["holdout_analysed"],False)
            self.assertEqual(pd.Timestamp(summary["confirmation_start"])-pd.Timestamp(summary["discovery_exclusive_end"]),
                             pd.Timedelta(days=10))
            self.assertTrue((plateaus.passing_grid_points==25).all())
            def no_signal(minute,r,configs):
                p=observations(minute,r,configs); p.signals.iloc[:,:]=0
                return p
            out,_,tests,plateaus,_=run_refined_study(data,replace(st,observe=no_signal),ref,output_dir=d)
            self.assertEqual(json.loads((out/"summary.json").read_text())["status"],"NO_DISCOVERY_SEEDS")
            self.assertTrue(tests.empty and plateaus.empty)


if __name__=="__main__":
    unittest.main()
