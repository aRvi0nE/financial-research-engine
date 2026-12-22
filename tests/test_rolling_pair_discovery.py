import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from rolling_pair_discovery import (RollingPairSpec, phase_plan, attached_run,
    inspect_anchor, prediction_summary, episodes, run_rolling_pair_discovery)
from research.general.panel_data import UniverseScreen

HAS_STATSMODELS=importlib.util.find_spec('statsmodels') is not None


class RollingPairTests(unittest.TestCase):
    def test_windows_and_disjoint_future_samples(self):
        ix=pd.date_range('2020-01-01 01:00','2025-07-02 23:00',freq='1h',tz='UTC')
        spec=RollingPairSpec('4h',(90,180),(30,90),30,.85,.60,6,.05)
        plans=phase_plan(ix,spec)
        for h in spec.forward_days:
            days=[t for _,t,hs in plans if h in hs]
            self.assertTrue(all(b-a>=pd.Timedelta(days=h) for a,b in zip(days,days[1:])))
            self.assertLessEqual(days[-1]+pd.Timedelta(days=h),pd.Timestamp('2025-07-02',tz='UTC'))
        self.assertEqual(attached_run(np.array([[0,1],[np.nan,1],[2,3],[4,5]]),True),slice(2,4))
        self.assertEqual(attached_run(np.array([[0,1],[np.nan,1],[2,3],[4,5]]),False),slice(0,1))

    def test_episode_gaps_censor_and_observed_failure_ends(self):
        rows=[]; base=pd.Timestamp('2024-01-01',tz='UTC')
        for i,ok in [(0,False),(1,True),(2,True),(3,False),(4,True),(6,True),(7,False)]:
            rows.append(dict(phase='history',asset_a='A',asset_b='B',lookback_days=90,
                             anchor=str(base+pd.Timedelta(days=30*i)),status='TESTED',nominal_pass=ok,holm_pass=False))
        ep=episodes(pd.DataFrame(rows),RollingPairSpec('4h',(90,),(30,),30,.85,.6,6,.05))
        self.assertEqual(ep.consecutive_passes.tolist(),[2,1,1])
        self.assertEqual(ep.left_censored.tolist(),[False,False,True])
        self.assertEqual(ep.right_censored.tolist(),[False,True,False])

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_stationarity_and_no_future_selection_leakage(self):
        rng=np.random.default_rng(42); ix=pd.date_range('2020-01-01',periods=2101,freq='4h',tz='UTC')
        x=rng.normal(0,.01,len(ix)).cumsum(); y=x+rng.normal(0,.002,len(ix)); z=x+.5*rng.normal(0,.01,len(ix)).cumsum()
        p=pd.DataFrame({'A':x,'B':y,'C':z},index=ix); t=ix[1440]
        s=RollingPairSpec('4h',(90,180),(30,90),30,.85,.60,6,.05)
        old,fw,_=inspect_anchor(p,list(p.columns),'history',t,(30,90),s)
        ab=old.loc[(old.asset_a=='A')&(old.asset_b=='B')]; self.assertTrue(ab.nominal_pass.all())
        c=old.loc[old.asset_b=='C']; self.assertFalse(c.nominal_pass.any())
        self.assertTrue(fw.loc[(fw.asset_a=='A')&(fw.asset_b=='B'),'frozen_pass'].all())
        self.assertFalse(fw.loc[fw.asset_b=='C','frozen_pass'].any())
        # Arbitrary later changes cannot alter the selection or the frozen beta.
        changed=p.copy(); changed.loc[changed.index>t,'B']+=np.linspace(0,3,(p.index>t).sum())
        new,fw2,_=inspect_anchor(changed,list(p.columns),'history',t,(30,90),s)
        pd.testing.assert_frame_equal(old,new)
        self.assertTrue(fw2.loc[(fw2.asset_a=='A')&(fw2.asset_b=='B'),'past_beta'].equals(fw.loc[(fw.asset_a=='A')&(fw.asset_b=='B'),'past_beta']))
        self.assertGreater(abs(fw2.loc[(fw2.asset_a=='A')&(fw2.asset_b=='B'),'mean_shift_z']).max(),10)
        # Missing first forward candle is not a silently substituted later sample.
        missing=p.copy();missing.loc[ix[1441],'B']=np.nan
        _,bad,_=inspect_anchor(missing,list(p.columns),'history',t,(30,),s)
        self.assertFalse(bad.loc[(bad.asset_a=='A')&(bad.asset_b=='B'),'frozen_testable'].any())
        summary=prediction_summary(fw,s)[0]
        self.assertEqual(summary['recent_pass']['frozen_rate'],1.)
        self.assertEqual(summary['recent_fail']['frozen_rate'],0.)

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_parallel_matches_serial(self):
        from research.general.runtime import runtime
        rng=np.random.default_rng(42); ix=pd.date_range('2020-01-01',periods=2101,freq='4h',tz='UTC')
        x=rng.normal(0,.01,len(ix)).cumsum(); y=x+rng.normal(0,.002,len(ix)); z=x+.5*rng.normal(0,.01,len(ix)).cumsum()
        prices=pd.DataFrame({'A':x,'B':y,'C':z},index=ix)
        s=RollingPairSpec('4h',(90,180),(30,90),30,.85,.60,6,.05)
        args=(prices,list(prices.columns),'history',ix[1440],(30,90),s)
        with runtime(1,share=False): p,f,m=inspect_anchor(*args)
        with runtime(2,share=False): q,g,n=inspect_anchor(*args)
        pd.testing.assert_frame_equal(p,q); pd.testing.assert_frame_equal(f,g); self.assertEqual(m,n)

    def test_config_uses_rolling_route(self):
        import runpy
        ns=runpy.run_path(str(Path(__file__).resolve().parents[1]/"configs"/"crypto_rolling_pairs.py"))
        self.assertIn("ROLLING_PAIR_SCREEN",ns)
        self.assertTrue(all(k not in ns for k in ("CONFIG","CONFIGS","PAIR_SCREEN")))
        self.assertEqual(pd.Timestamp(ns["ROLLING_PAIR_SCREEN"]["cutoff"]),pd.Timestamp("2025-07-03T00:00:00Z"))

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_end_to_end_and_verified_resume(self):
        rng=np.random.default_rng(52);ix=pd.date_range('2020-01-02','2025-07-04',freq='1D',tz='UTC')
        x=rng.normal(0,.01,len(ix)).cumsum();y=x+rng.normal(0,.001,len(ix)); z=x+.5*rng.normal(0,.01,len(ix)).cumsum()
        prices=pd.DataFrame(np.exp(np.c_[x,y,z]),index=ix,columns=['A','B','C'])
        eligible=pd.DataFrame(True,index=ix,columns=['B','C']);eligible.loc[eligible.index<'2022-01-01','C']=False
        panel=pd.concat({'close':prices,'quote_volume':prices*0+100,'universe_eligible':eligible},axis=1)
        class Loader:
            frequency='1d';screen=UniverseScreen('A',30,2,.85,'1d');delistings=()
            def load(self,source,cutoff): return panel.loc[panel.index<cutoff]
        s=RollingPairSpec('1d',(90,180),(30,90),30,.85,.60,2,.05)
        with tempfile.TemporaryDirectory() as d:
            kw=dict(data='none',loader=Loader(),cutoff='2025-07-03T00:00:00Z',spec=s,output_dir=d)
            path=run_rolling_pair_discovery(**kw); report=json.loads((path/'summary.json').read_text())
            self.assertEqual(report['status'],'COMPLETE');self.assertFalse(report['holdout_evaluated'])
            self.assertTrue((path/'persistence.png').exists());self.assertTrue((path/'pair_persistence.csv').exists())
            p=pd.read_csv(path/'rolling_states.csv');f=pd.read_csv(path/'forward_results.csv')
            self.assertFalse((p.loc[p.anchor<'2022-01-01','asset_b']=='C').any())
            actual=f.loc[f.forward_segment_start.notna()]
            self.assertGreater(len(actual),0)
            self.assertTrue((pd.to_datetime(actual.forward_segment_start,utc=True)>pd.to_datetime(actual.anchor,utc=True)).all())
            # Resume the same snapshots and reconstruct precisely the same summary.
            self.assertEqual(run_rolling_pair_discovery(**kw,resume_run=path),path)
            self.assertEqual(json.loads((path/'summary.json').read_text()),report)
            snap=next((path/'snapshots').iterdir())
            with (snap/'past.csv').open('a') as h: h.write('corruption')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                run_rolling_pair_discovery(**kw,resume_run=path)
            class BadLoader(Loader):
                def load(self,source,cutoff): return panel
            with self.assertRaisesRegex(ValueError,'Holdout exposure'):
                run_rolling_pair_discovery(**{**kw,'loader':BadLoader()})

if __name__=='__main__': unittest.main()
