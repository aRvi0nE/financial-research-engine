"""Integration checks for the current engine; no actual market data or holdout."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from research.general import ResearchProtocol, ResearchClock, StrategySpec, ParameterSweep, ExecutionSpec, run_engine
from research.general.selection_pipeline import make_adapter, select_fit, target_returns
from research.general.inference import test_family
from research.general.pipeline import load_development
from research.market_clock import sequence_index

def identity(x): return x

def predictor(close,x):
    return np.sign(close.diff())*(.7+.05*x)

def constant(close,x):
    return pd.Series(1.,index=close.index)

def fixture(n=420):
    rng=np.random.default_rng(42)
    # Strong, deterministic persistence is intentional: exercise all gates.
    sign=np.where((np.arange(n)//8)%2,-1.,1.)
    r=sign*rng.uniform(.005,.02,n)
    ix=pd.bdate_range("2010-01-01",periods=n,tz="UTC")
    return pd.DataFrame(dict(timestamp=ix,close=100*np.exp(np.cumsum(r))))

def policy():
    return ResearchProtocol(("1d","2d"),clock=ResearchClock(1,{"1d":1},252),
        initial_days=320,evaluation_days=40,block_days=4,n_boot=199,
        cusum_span=5,cusum_threshold=.05,adaptive_days=10)

def strategy(fn=predictor):
    return StrategySpec("synthetic",fn,(ParameterSweep("x",(1.,2.,3.),(1.,2.,3.),coordinate_to_value=identity),),
        frequencies=("1d",))

class CurrentPipelineTests(unittest.TestCase):
    def test_market_endpoints_use_rows_not_weekends(self):
        p=policy()
        ix=sequence_index(5,1)
        close=pd.Series([100.,110.,120.,130.,140.],index=ix)
        y=target_returns(close,ix[:3],("2d",),p)
        np.testing.assert_allclose(y["2d"],[.2,130/110-1,140/120-1])

    def test_family_batch_invariance(self):
        p=policy()
        rng=np.random.default_rng(4)
        ix=sequence_index(180,1)
        x=np.tile([-1.,1.],90)
        y=x*.01+rng.normal(0,.01,180)
        X=pd.DataFrame({"a":x,"b":-x,"c":np.ones(180)},index=ix)
        Y=pd.DataFrame({"1d":y},index=ix)
        plan=[("1d",c,"1d") for c in X]
        a=test_family({"1d":X},{"1d":Y},plan,replace(p,batch_size=1,alternative="two-sided"))
        b=test_family({"1d":X},{"1d":Y},plan,replace(p,batch_size=100,alternative="two-sided"))
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-12)
        self.assertTrue(a.iloc[0].significant_positive)
        self.assertFalse(a.iloc[1].significant_positive)
        self.assertEqual(a.iloc[2].status,"NOT_TESTABLE")
        self.assertAlmostEqual(a.iloc[0].adjusted_p,a.iloc[1].adjusted_p)

    def test_development_holdout_ignored(self):
        f=fixture(); cut=f.timestamp.iloc[-20]
        a,_=load_development(f,cut)
        f.loc[f.timestamp>=cut,"close"]=-999
        b,_=load_development(f,cut)
        pd.testing.assert_frame_equal(a,b)

    def test_full_positive_and_cash_pipeline(self):
        f=fixture()
        p=policy()
        with TemporaryDirectory() as d:
            out=run_engine(f,strategy(),ExecutionSpec(cost_per_side=.001),protocol=p,
                cutoff=f.timestamp.iloc[-1]+pd.Timedelta(days=1),instrument_kind="spot",output_dir=d)
            import json
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["fold_count"],2)
            self.assertGreater(summary["elapsed_seconds"],0)
            self.assertTrue(all(x["fold_seconds"]>=x["timing_seconds"]["total"] for x in summary["folds"]))
            self.assertTrue(all("confirmation_inference" in x["timing_seconds"] for x in summary["folds"]))
            self.assertTrue(all(x["representatives"]==1 for x in summary["folds"]),summary)
            self.assertTrue(all(x["new_parameter_tuples"]>0 for x in summary["folds"]))
            self.assertTrue((out/"daily.csv").exists())
            self.assertFalse(summary["holdout_evaluated"])
            out=run_engine(f,strategy(constant),ExecutionSpec(cost_per_side=.001),protocol=p,
                cutoff=f.timestamp.iloc[-1]+pd.Timedelta(days=1),instrument_kind="spot",output_dir=d)
            summary=json.loads((out/"summary.json").read_text())
            self.assertTrue(all(x["representatives"]==0 for x in summary["folds"]))
            np.testing.assert_allclose(pd.read_csv(out/"daily.csv").strategy,1.)

    def test_plan_frozen_before_confirmation(self):
        f=fixture(360)
        f=f.set_index("timestamp"); f.index=sequence_index(len(f),1)
        reversed_f=f.copy()
        p=policy(); split=(f.index[0]+(f.index[-1]-f.index[0])*p.discovery_fraction).normalize()
        ix=f.index>=split
        rng=np.random.default_rng(12)
        reversed_f.loc[ix,"close"]=f.close.loc[~ix].iloc[-1]*np.exp(np.cumsum(np.tile([.03,-.03],int(np.ceil(ix.sum()/2)))[:ix.sum()]+rng.normal(0,.001,ix.sum())))
        adapter=make_adapter(strategy(),p)
        with TemporaryDirectory() as d:
            a=select_fit(f,adapter,p,Path(d)/"a")
            b=select_fit(reversed_f,adapter,p,Path(d)/"b")
            self.assertEqual(a.status,"CONFIRMED_PLATEAUS")
            self.assertEqual(len(b.representatives),0)
            self.assertEqual((Path(d)/"a"/"refinement_plan.csv").read_bytes(),
                             (Path(d)/"b"/"refinement_plan.csv").read_bytes())

    def test_sparse_inference_matches_original(self):
        from research.general.signal_study import SignalPanel
        rng=np.random.default_rng(44)
        ix=pd.date_range("2020-01-01",periods=90,tz="UTC")
        X=pd.DataFrame({"a":rng.choice([-1,0,1.],90),"b":rng.choice([-1,0,1.],90)},index=ix)
        Y=pd.DataFrame({"1d":.01*X.a+rng.normal(0,.01,90)},index=ix)
        p=ResearchProtocol(("1d",),block_days=4,n_boot=199)
        # Frozen numerical reference recorded from the previous engine.
        old={"effect_pct":[1.8459044562501532,0.16464431997963327],
             "statistic":[5.045208672611302,0.5478073275467558],
             "adjusted_p":[0.005,0.48]}
        new=test_family({"x":X},{"x":Y},[("x",c,"1d") for c in X],p,sparse=True)
        for k in ("effect_pct","statistic","adjusted_p"):
            np.testing.assert_allclose(old[k],new[k],rtol=1e-12,atol=1e-12)

    def test_session_grid_uses_shared_selection(self):
        from research.general.signal_study import StudySpec, SignalPanel
        from research.general.parameter_refinement import AxisRefinement, RefinementSpec
        from research.general import SessionStrategy
        def observe(data,rep,configs):
            x=np.sign(data.close.diff())
            return SignalPanel(pd.DataFrame({c:x for c in configs},index=data.index))
        p=ResearchProtocol(("1d",),block_days=4,n_boot=199,initial_days=300,evaluation_days=40)
        strategy=SessionStrategy(StudySpec("session",("x",),{"x":(1.,2.,3.)},("1d",),4,observe),
                                 RefinementSpec({"x":AxisRefinement()}))
        f=fixture(360).set_index("timestamp")
        f.index=pd.date_range("2010-01-01",periods=len(f),tz="UTC")
        with TemporaryDirectory() as d:
            fit=select_fit(f,make_adapter(strategy,p),p,Path(d))
            self.assertEqual(fit.status,"CONFIRMED_PLATEAUS")
            self.assertEqual(len(fit.representatives),1)

    def test_weight_training_executes_portfolio(self):
        import shutil
        from research.general.weighting import _fit
        if shutil.which("g++") is None: self.skipTest("C++ compiler not installed")
        n=250
        rng=np.random.default_rng(13)
        start=pd.Timestamp("2000-01-01",tz="UTC")
        times=sequence_index(n,1)
        close=np.exp(np.cumsum(rng.normal(.001,.01,n)))*100
        x=np.column_stack([np.ones(n),rng.choice([-1.,1.],n)])
        with TemporaryDirectory() as d:
            out=Path(d)/"weights"
            w,report=_fit([("r","a"),("r","b")],out,ExecutionSpec(),
                          Path(d)/"search",prepared_override=(times,close,x,start,n),
                          real_times=times,annualization=252)
            self.assertEqual(report["status"],"TRAINED")
            self.assertTrue(np.all(w>=0))
            self.assertAlmostEqual(w.sum(),1.)
            self.assertEqual(report["pbo"]["number_of_splits"],12870)
            self.assertTrue((out/"weight_windows.csv").is_file())

    def test_futures_roll_costs_and_ruin(self):
        from research.general.futures_execution import FuturesPortfolio,FuturesSettings
        ix=pd.date_range("2020-01-01",periods=4,tz="UTC")
        with TemporaryDirectory() as d:
            s=FuturesSettings("T",1000,1,2,.25,1,0,1,50,40,"long_short")
            p=FuturesPortfolio(Path(d)/"ledger.parquet",Path(d)/"rolls.csv",s)
            # Old contract 100 -> 101, new opens at 110 and moves 111 -> 112.
            # Exactly $6 PnL and $4 commissions; no artificial roll jump.
            p.raw=pd.DataFrame(dict(price=[100.,101.,111.,112.],cost=1.,roll=[False,True,False,False],
                              next_price=[np.nan,110.,np.nan,np.nan],next_cost=[np.nan,1.,np.nan,np.nan]),index=ix)
            equity=p._simulate(ix,np.ones(4),np.zeros(4,bool),True)[:,0]
            np.testing.assert_allclose(equity,[.999,.999,1.001,1.002])
            # A large gap causes a ruined account; subsequent rebound cannot resurrect it.
            p.raw.loc[:,"price"]=[100.,1000.,10.,11.]
            p.raw.loc[:,"roll"]=False
            equity=p._simulate(ix,-np.ones(4),np.zeros(4,bool),True)[:,0]
            np.testing.assert_allclose(equity,[.999,0,0,0])

    def test_completed_selection_reuse(self):
        import json
        f=fixture()
        p=policy()
        with TemporaryDirectory() as d:
            kwargs=dict(data=f,strategy=strategy(),protocol=p,cutoff=f.timestamp.iloc[-1]+pd.Timedelta(days=1),
                        instrument_kind="spot",output_dir=d)
            prior=run_engine(**kwargs)
            a=run_engine(**kwargs,execution=ExecutionSpec(cost_per_side=.001),reuse_selection="latest")
            b=run_engine(**kwargs,execution=ExecutionSpec(cost_per_side=.001))
            pd.testing.assert_frame_equal(pd.read_csv(a/"daily.csv"),pd.read_csv(b/"daily.csv"))
            sa=json.loads((a/"summary.json").read_text())
            self.assertTrue(all(x["selection_reused"] for x in sa["folds"]))
            f.loc[0,"close"]+=1
            with self.assertRaisesRegex(ValueError,"data_hash"):
                run_engine(**kwargs,execution=ExecutionSpec(),reuse_selection=prior)

    def test_native_futures_matches_reference(self):
        from research.general.futures_execution import FuturesPortfolio,FuturesSettings
        rng=np.random.default_rng(128)
        n=1000; k=7
        ix=pd.date_range("2020-01-01",periods=n,freq="min",tz="UTC")
        roll=np.zeros(n,bool); roll[[55,189,800]]=True
        price=1000+np.cumsum(rng.normal(0,2,n))
        new=np.where(roll,price+20,np.nan)
        price[1:]+=np.cumsum(roll[:-1])*20
        new=np.where(roll,price+20,np.nan)
        cost=rng.uniform(1,3,n); next_cost=np.where(roll,cost+1,np.nan)
        target=rng.choice([-1.,-.7,-.5,-.49,0.,.49,.5,.7,1.],(n,k))
        force=rng.random(n)<.01
        for position in ("long_cash","long_short"):
            s=FuturesSettings("T",500,3,2,.25,1,1,8,90,75,position)
            p=FuturesPortfolio("unused","unused",s)
            p.raw=pd.DataFrame(dict(price=price,cost=cost,roll=roll,next_price=new,next_cost=next_cost),index=ix)
            # Original vectorized Python reference from pre-native engine.
            equity=np.full(k,s.capital_usd,dtype=float); pos=np.zeros(k,int); stopped=np.zeros(k,bool)
            mark=price[0]; expected=[]
            for j in range(n):
                equity+=pos*s.multiplier_usd*(price[j]-mark)
                bad=(equity<=0)|((pos!=0)&(equity<s.maintenance_margin_usd*np.abs(pos)))
                equity[bad]-=np.abs(pos[bad])*cost[j]; pos[bad]=0; stopped|=bad
                desired=np.sign(target[j])*np.floor(np.abs(target[j])*s.max_contracts+.5)
                if position=="long_cash": desired=np.maximum(desired,0)
                desired=np.where(stopped|force[j]|(j==n-1),0,desired).astype(int)
                cap=np.floor(np.maximum(equity-np.abs(pos)*cost[j],0.)/
                            (s.initial_margin_usd+(next_cost[j] if roll[j] else cost[j]))).astype(int)
                desired=np.clip(desired,-cap,cap)
                if roll[j]:
                    equity-=np.abs(pos)*cost[j]+np.abs(desired)*next_cost[j]; mark=new[j]
                else:
                    equity-=np.abs(desired-pos)*cost[j]; mark=price[j]
                pos=desired; ruined=equity<=0; stopped|=ruined; pos[ruined]=0; equity[ruined]=0.
                expected.append(np.maximum(equity,0.)/s.capital_usd)
            expected=np.array(expected)
            np.testing.assert_array_equal(p._simulate(ix,target,force,True),expected)
            ends=np.arange(9,n,10)
            np.testing.assert_array_equal(p._simulate(ix,target,force,True,ends=ends),expected[ends])

    def test_futures_weight_search(self):
        from research.general.futures_execution import FuturesPortfolio,FuturesSettings
        from types import SimpleNamespace
        ix=sequence_index(260,1)
        rng=np.random.default_rng(42)
        f=pd.DataFrame({"close":100+np.cumsum(rng.normal(0,1,len(ix)))},index=ix)
        p=FuturesPortfolio("unused","unused",FuturesSettings("T",250000.,1,2.,.25,1.,1.,8.,30000.,25000.,"long_short"))
        p.raw=pd.DataFrame(dict(price=f.close,cost=1.,roll=False,next_price=np.nan,next_cost=np.nan),index=ix)
        class Adapter:
            def scores(self,data,fit,query):
                j=(query.asi8-ix[0].value)//pd.Timedelta("1d").value
                return np.column_stack([np.ones(len(query)),np.where(j%3==0,1.,-1.)])
        with TemporaryDirectory() as d:
            equal,trained,report=p.prepare_fold(Adapter(),SimpleNamespace(representatives=(("r","a"),("r","b"))),
                f.iloc[:250],f.iloc[250:],ix,policy(),Path(d),None)
            self.assertEqual(report["status"],"TRAINED")
            self.assertEqual(report["pbo"]["number_of_weight_combinations"],101)
            self.assertEqual(report["pbo"]["number_of_splits"],12870)
            self.assertEqual(equal.shape,(10,))
            self.assertEqual(trained.shape,(10,))

    def test_config_examples_construct(self):
        import runpy
        from research.general.selection_pipeline import _validate_grid
        for path in ("configs/nq_inverse.py","configs/nq_inverse_backtest.py","configs/btc_donchian.py","configs/btc_intraday.py"):
            conf=runpy.run_path(path)["CONFIG"]
            adapter=make_adapter(conf["strategy"],conf["protocol"])
            for grid in adapter.grids: _validate_grid(grid)


if __name__=="__main__": unittest.main()
