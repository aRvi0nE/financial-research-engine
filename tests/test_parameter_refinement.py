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
    neighborhood_plan, maximal_refined_boxes,
)
from research.general.signal_study import (
    StudySpec, SignalPanel,
)


from research.general import ResearchProtocol, SessionStrategy
from research.general.selection_pipeline import make_adapter, select_fit
from research.general.inference import test_family

def maximal_boxes(mask, minimum):
    """Independent exhaustive oracle for the small test masks."""
    from itertools import combinations
    boxes=[]
    for intervals in product(*(list(combinations(range(n+1),2)) for n in mask.shape)):
        if any(b-a<minimum for a,b in intervals): continue
        if not mask[tuple(slice(a,b) for a,b in intervals)].all(): continue
        maximal=True
        for axis,(a,b) in enumerate(intervals):
            for interval in ((a-1,b),(a,b+1)):
                if interval[0]<0 or interval[1]>mask.shape[axis]: continue
                ext=list(intervals); ext[axis]=interval
                if mask[tuple(slice(c,d) for c,d in ext)].all(): maximal=False
        if maximal: boxes.append(tuple((a,b-1) for a,b in intervals))
    return boxes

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
        p={"a":first,"b":second}
        y={"a":target,"b":target.loc[second.index]}
        protocol=ResearchProtocol(("1min","2min"),block_days=10,n_boot=199)
        plan=[(r,c,h) for r in p for c in p[r] for h in y[r]]
        whole=test_family(p,y,plan,replace(protocol,batch_size=100),sparse=True)
        batched=test_family(p,y,plan,replace(protocol,batch_size=1),sparse=True)
        pd.testing.assert_frame_equal(whole,batched,check_exact=False,rtol=1e-10,atol=1e-12)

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
        ref=RefinementSpec({k:AxisRefinement() for k in st.axes},batch_size=7)
        data=synthetic()
        p=ResearchProtocol(("1min",),block_days=10,n_boot=199)
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"positive"
            fit=select_fit(data,make_adapter(SessionStrategy(st,ref),p),p,output)
            summary=fit.summary
            self.assertEqual(summary["coarse_significant"],18)
            self.assertEqual(summary["planned_refinement"],242)
            self.assertEqual(summary["confirmation_significant"],242)
            self.assertEqual(summary["plateaus"],2)
            self.assertEqual(summary["representatives"],1)
            self.assertEqual(pd.Timestamp(summary["confirmation_start"])-pd.Timestamp(summary["discovery_exclusive_end"]),pd.Timedelta(days=10))
            self.assertTrue((pd.read_csv(output/"plateaus.csv").passing_grid_points==121).all())
            def no_signal(minute,r,configs):
                panel=observations(minute,r,configs); panel.signals.iloc[:,:]=0
                return panel
            output=Path(d)/"no_signal"
            fit=select_fit(data,make_adapter(SessionStrategy(replace(st,observe=no_signal),ref),p),p,output)
            self.assertEqual(fit.status,"INSUFFICIENT_OBSERVATIONS")
            self.assertFalse((output/"confirmation.csv").exists())
            self.assertFalse(fit.representatives)


if __name__=="__main__":
    unittest.main()
