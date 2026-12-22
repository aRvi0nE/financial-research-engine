import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from research.general.perpetual_sleeves import replay_pairs,ExecutionBlocked,PerpetualSettings
from research.general.perpetual_native import replay_pairs_native
from research.general.ledger_checkpoints import RepresentativeCheckpoints
from strategies.btc_residual import ExecutionFeatures,execution_intents
from test_btc_residual import synthetic,hourly_study

class NativePerpetualTest(unittest.TestCase):
    def parity(self,*args,**kwargs):
        try: x,d=replay_pairs(*args,**kwargs)
        except ExecutionBlocked as exc:
            with self.assertRaises(ExecutionBlocked) as got: replay_pairs_native(*args,**kwargs)
            self.assertEqual(str(got.exception),str(exc));return
        y,e=replay_pairs_native(*args,**kwargs)
        np.testing.assert_allclose(x,y,atol=2e-12,rtol=2e-10)
        self.assertEqual(d.keys(),e.keys())
        for k,v in d.items():
            if isinstance(v,float): np.testing.assert_allclose(v,e[k],atol=2e-12,rtol=2e-10,err_msg=k)
            else: self.assertEqual(v,e[k],k)
    def test_many_synthetic_paths(self):
        for seed in range(24):
            rng=np.random.default_rng(seed);n=500;m=17
            p=100*np.exp(np.cumsum(rng.normal(0,.01,(n,m+1)),axis=0))
            ev=rng.random((n,m))<.055
            active=np.zeros_like(ev)
            for i in range(n):
                active[i]=ev[i] if i==0 else ev[i]|(active[i-1]&(rng.random(m)>.18))
            b=rng.uniform(.25,2.,ev.shape);rate=rng.normal(0,.0001,p.shape)*(np.arange(n)[:,None]%8==0)
            seen=rate!=0; fresh=np.ones(p.shape,bool)
            zero=np.zeros(p.shape,bool)
            for _ in range(25):
                i,j=rng.integers(1,n-2),rng.integers(0,m+1)
                p[i,j]=np.nan;zero[i,j]=(i%2==0)
            for side in (-1,1):
                with self.subTest(seed=seed,side=side):
                    self.parity(p,ev,active,b,rate,seen,fresh,side,5,.001,.1,
                                zero_volume=zero,allow_missing_funding_price_proxy=True,
                                first_funding=np.arange(m+1)%10,close_before_boundary=True)
    def test_blockers_and_liquidation(self):
        p=np.array([[100,100],[100,105],[100,106],[100,107],[100,108]],float)
        ev=np.array([[1],[0],[0],[0],[0]],bool);active=np.ones_like(ev)
        b=np.ones_like(ev,float);rate=np.zeros_like(p);seen=np.zeros_like(p,bool);fresh=np.ones_like(p,bool)
        args=[p,ev,active,b,rate,seen,fresh,1,1,.001,.1]
        self.parity(*args,first_funding=[1,0])
        fresh[0,1]=False;self.parity(*args);fresh[0,1]=True
        fresh[1,1]=False;self.parity(*args);fresh[1,1]=True
        rate[1,1]=.001;seen[1,1]=True;p[1,1]=np.nan
        self.parity(*args);self.parity(*args,allow_missing_funding_price_proxy=True)
        self.parity(*args,delisting_indices=[1])
        p[-1,1]=np.nan;self.parity(*args,allow_missing_funding_price_proxy=True)
        p[1,1]=1;p[1,0]=500;p[-1,1]=110
        self.parity(*args)
    def test_native_without_reference_fallback(self):
        for seed in range(8):
            rng=np.random.default_rng(seed);n=1200;m=12
            p=100*np.exp(np.cumsum(rng.normal(0,.003,(n,m+1)),axis=0))
            ev=rng.random((n,m))<.035
            active=np.zeros_like(ev)
            for i in range(n):
                active[i]=ev[i] if i==0 else ev[i]|(active[i-1]&(rng.random(m)>.2))
            b=rng.uniform(.25,2.,ev.shape);rate=rng.normal(0,.0001,p.shape)*(np.arange(n)[:,None]%8==0)
            seen=rate!=0; fresh=np.ones(p.shape,bool)
            for _ in range(30):
                i,j=rng.integers(1,n-2),rng.integers(0,m+1);p[i,j]=np.nan
            args=(p,ev,active,b,rate,seen,fresh,1 if seed%2 else -1,30,.001,.1)
            kw=dict(allow_missing_funding_price_proxy=True,close_before_boundary=True)
            with patch("research.general.perpetual_sleeves.replay_pairs",side_effect=AssertionError("unexpected fallback")):
                self.parity(*args,**kw)

    def test_feature_reuse_exact(self):
        study=hourly_study(beta_days=3,z_days=3,representations=("1h","4h"))
        d=synthetic(25);universe=study.universe(d)
        price=d["close"].iloc[100:];symbols=list(price.columns[1:])
        for r in study.representations:
            cached=ExecutionFeatures(study,d,r,price.index,symbols,universe)
            for look,z in [(3,1.),(3,1.5),(8,1.2),(8,2.1)]:
                params=dict(lookback_bars=look,z_threshold=z)
                for side in (-1,1):
                    a=execution_intents(study,d,r,params,side,price,universe)
                    b=cached.intents(params,side)
                    for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    def test_interrupted_ledger_reuses_finished_representative(self):
        from types import SimpleNamespace
        from strategies.btc_residual import ResidualPerpetualLedger
        from research.general.perpetual_native import replay_pairs_native
        study=hourly_study(beta_days=3,z_days=3,representations=("1h",))
        d=synthetic(25);start=d.index[0].ceil("D")+pd.Timedelta(days=12)
        end=start+pd.Timedelta(days=3)
        times=pd.date_range(d.index[0].normalize(),end,freq="8h")
        q=pd.DataFrame([(s,t,8,.0001) for s in d["close"] for t in times],
                       columns=["symbol","funding_time","interval_hours","rate"])
        fit=SimpleNamespace(representatives=[("1h","x"),("1h","y")],
            bank={"x":{"value":{"lookback_bars":3,"z_threshold":1.}},
                  "y":{"value":{"lookback_bars":3,"z_threshold":1.5}}})
        ledger=ResidualPerpetualLedger(study,PerpetualSettings("unused"),1)
        with tempfile.TemporaryDirectory() as root,patch("research.general.perpetual_sleeves.read_funding",return_value=q):
            dest=Path(root)/"interrupted"
            calls=[]
            def crash(*a,**kw):
                calls.append(True)
                if len(calls)==2: raise RuntimeError("simulated interruption")
                return replay_pairs_native(*a,**kw)
            with patch("research.general.perpetual_native.replay_pairs_native",side_effect=crash):
                with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
                    ledger(d,fit,start,end,dest)
            self.assertEqual(len(list((dest/"representatives").glob("*.json"))),1)
            with patch("research.general.perpetual_native.replay_pairs_native",wraps=replay_pairs_native) as replay:
                resumed=ledger(d,fit,start,end,dest)
                self.assertEqual(replay.call_count,1)
            fresh=ledger(d,fit,start,end,Path(root)/"fresh")
            pd.testing.assert_frame_equal(resumed,fresh,check_exact=True)
            self.assertEqual(list(resumed.columns),["1h|x","1h|y"])

    def test_checkpoint_roundtrip(self):
        days=pd.date_range("2020-01-02",periods=3,tz="UTC")
        s=pd.Series([.01,-.02,.04],index=days)
        with tempfile.TemporaryDirectory() as d:
            a=RepresentativeCheckpoints(d,{"phase":"a"},days)
            self.assertIsNone(a.read("5min|0/r0001"))
            a.write("5min|0/r0001",s,{"ending_equity":float(np.prod(1+s))})
            got,_=a.read("5min|0/r0001")
            pd.testing.assert_series_equal(s,got,check_exact=True)
            with self.assertRaises(ValueError): RepresentativeCheckpoints(d,{"phase":"b"},days).read("5min|0/r0001")
            f=next((Path(d)/"representatives").glob("*.json"))
            x=json.loads(f.read_text());x["record"]["daily_returns"][0]=.5;f.write_text(json.dumps(x))
            with self.assertRaises(ValueError): a.read("5min|0/r0001")
