import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from strategies.btc_residual import ResidualStudy, entry_states
from research.general.selection_pipeline import PanelStrategy, make_adapter, select_fit
from research.general.parameter_refinement import AxisRefinement, RefinementSpec
from research.general.config import ResearchProtocol
from research.general.inference import test_family
from research.general.panel_data import MinuteParquetPanel

def hourly_study(cls=ResidualStudy,**overrides):
    values=dict(representations=("1h","4h"),base_frequency="1h",
        lookback_bars=(3,8,16,32),z_thresholds=(1.,1.5,2.,2.5),
        beta_days=30,z_days=30,universe_size=30,universe_days=30,
        universe_frequency="1h",min_history_fraction=.85,benchmark="BTCUSDT")
    return cls(**{**values,**overrides})

def synthetic(days=180):
    rng=np.random.default_rng(42)
    idx=pd.date_range("2020-01-01 01:00",periods=days*24,freq="h",tz="UTC")
    market=rng.normal(0,.002,len(idx))
    prices={"BTCUSDT":100*np.exp(np.cumsum(market))}
    for j in range(3):
        noise=rng.normal(0,.005,len(idx))
        prices["ALT"+str(j)]=100*np.exp(np.cumsum((1+j/4)*market)+noise)
    price=pd.DataFrame(prices,index=idx)
    volume=pd.DataFrame(1e6,index=idx,columns=price.columns)
    return pd.concat({"close":price,"quote_volume":volume},axis=1)

class ResidualTests(unittest.TestCase):
    def test_entry_hysteresis(self):
        z=[0.,-2.,-3.,-1.,np.nan,-.2,0.,2.,3.,1.,-2.,-3.,0.]
        events,states=entry_states(z,np.ones(len(z),bool),np.ones(len(z),bool),1.5)
        np.testing.assert_equal(events,[0,1,0,0,np.nan,0,0,-1,0,0,1,0,0])
        np.testing.assert_equal(states,[0,1,1,1,1,1,0,-1,-1,-1,1,1,0])
    def test_causal_beta_and_signals(self):
        study=hourly_study(beta_days=5,z_days=5)
        df=synthetic()
        train=df.iloc[:2500]
        settings={"x":{"lookback_bars":3,"z_threshold":1.},"y":{"lookback_bars":8,"z_threshold":1.5}}
        h=("4h","12h")
        for r in ("1h","4h"):
            X,Y=study.observe(train,r,settings,h)
            xx,yy=study.observe(df,r,settings,h)
            self.assertGreater(len(X),100)
            pd.testing.assert_frame_equal(X,xx.loc[X.index])
            pd.testing.assert_frame_equal(Y,yy.loc[Y.index])
            self.assertLessEqual(X.index.get_level_values(0).max()+pd.Timedelta("12h"),train.index[-1])
    def test_datetime_units_preserve_observations(self):
        study=hourly_study(beta_days=5,z_days=5)
        reference=synthetic()
        reference.index=reference.index.as_unit("ns")
        settings={"x":{"lookback_bars":3,"z_threshold":1.},
                  "y":{"lookback_bars":8,"z_threshold":1.5}}
        h=("4h","12h")
        for r in ("1h","4h"):
            X,Y=study.observe(reference,r,settings,h)
            self.assertGreater(len(X),100)
            span=X.index.get_level_values("timestamp")
            self.assertGreater((span.max()-span.min()).days,100)
            for unit in ("us","ms","s"):
                frame=reference.copy(deep=False)
                frame.index=frame.index.as_unit(unit)
                xx,yy=study.observe(frame,r,settings,h)
                pd.testing.assert_frame_equal(X,xx)
                pd.testing.assert_frame_equal(Y,yy)

    def test_panel_rejects_misdated_observations(self):
        class BrokenStudy(ResidualStudy):
            def observe(self,data,r,configs,horizons,start=None):
                X,Y=super().observe(data,r,configs,horizons,start)
                t=X.index.get_level_values("timestamp")
                bad=pd.to_datetime(t.as_unit("us").asi8,unit="ns",utc=True)
                ix=pd.MultiIndex.from_arrays([bad,X.index.get_level_values("instrument")],
                                             names=["timestamp","instrument"])
                return X.set_axis(ix),Y.set_axis(ix)
        plugin=PanelStrategy(hourly_study(BrokenStudy,beta_days=5,z_days=5),
            RefinementSpec({"lookback_bars":AxisRefinement(integer=True),
                            "z_threshold":AxisRefinement()}),None,{"test":True})
        p=ResearchProtocol(horizons=("4h",),block_days=4,n_boot=99)
        adapter=make_adapter(plugin,p)
        bank={"x":{"value":{"lookback_bars":3,"z_threshold":1.}}}
        with self.assertRaisesRegex(ValueError,"supplied source clock"):
            adapter.observations(synthetic(),None,bank)
    def test_synchronized_inference(self):
        t=pd.date_range("2020-01-01",periods=80,freq="D",tz="UTC")
        p=ResearchProtocol(horizons=("4h",),block_days=5,n_boot=99)
        rng=np.random.default_rng(3)
        x=np.tile([-1,1],40);y=.05*x+rng.normal(0,.01,len(t))
        a=test_family({"r":pd.DataFrame({"c":x},index=t)},
            {"r":pd.DataFrame({"4h":y},index=t)},[("r","c","4h")],p,sparse=True)
        ix=pd.MultiIndex.from_product([t,["A","B"]],names=["timestamp","instrument"])
        b=test_family({"r":pd.DataFrame({"c":np.repeat(x,2)},index=ix)},
            {"r":pd.DataFrame({"4h":np.repeat(y,2)},index=ix)},[("r","c","4h")],p,sparse=True)
        # Repeated perfectly dependent pairs must not improve significance.
        np.testing.assert_allclose(a.statistic,b.statistic,rtol=1e-12)
        np.testing.assert_allclose(a.adjusted_p,b.adjusted_p)
    def test_integration(self):
        study=hourly_study(beta_days=5,z_days=5)
        plugin=PanelStrategy(study,RefinementSpec({"lookback_bars":AxisRefinement(integer=True),
            "z_threshold":AxisRefinement()}),None,{"test":True})
        p=ResearchProtocol(horizons=("4h",),block_days=4,n_boot=99)
        with tempfile.TemporaryDirectory() as d:
            fit=select_fit(synthetic(),make_adapter(plugin,p),p,Path(d))
            self.assertGreater(fit.summary["discovery_family"]["tested_comparisons"],0)
            self.assertTrue((Path(d)/"selection_summary.json").is_file())
            if fit.summary["coarse_significant"]:
                self.assertTrue((Path(d)/"confirmation.csv").is_file())
    def test_public_engine(self):
        import json
        from research.general.pipeline import run_engine
        study=hourly_study(beta_days=5,z_days=5)
        frame=synthetic(days=190)
        frame.index=frame.index.as_unit("us")
        class Loader:
            def load(self,source,cutoff):
                return frame.loc[frame.index<cutoff]
        plugin=PanelStrategy(study,RefinementSpec({"lookback_bars":AxisRefinement(integer=True),
            "z_threshold":AxisRefinement()}),Loader(),{"test":True})
        p=ResearchProtocol(horizons=("4h",),block_days=4,n_boot=99,initial_days=100,evaluation_days=35)
        cutoff=frame.index[-1]-pd.Timedelta(days=10)
        with tempfile.TemporaryDirectory() as d:
            out=run_engine("test",plugin,protocol=p,cutoff=cutoff,instrument_kind="futures",output_dir=d)
            manifest=json.loads((out/"manifest.json").read_text())
            report=json.loads((out/"summary.json").read_text())
            self.assertLess(pd.Timestamp(manifest["development_end"]),cutoff)
            self.assertFalse(report["holdout_evaluated"])
            self.assertGreater(report["fold_count"],0)
            for fold in report["folds"]:
                self.assertGreater(fold["discovery_family"]["calendar_days"],20)
                self.assertGreater(fold["discovery_family"]["tested_comparisons"],0)
                self.assertIn(fold["execution_status"],["BLOCKED_EXECUTION_CONFIGURATION","NO_ELIGIBLE_SIGNALS"])
    def test_parquet(self):
        try: import pyarrow
        except ImportError: self.skipTest("pyarrow unavailable")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"raw";root.mkdir()
            t=pd.date_range("2020-01-01",periods=240,freq="min",tz="UTC")
            q=pd.DataFrame({"symbol":"BTCUSDT","open_time":t,"close":np.arange(240)+100.,"quote_volume":1.})
            q=q.drop(120) # third hour incomplete, fourth is holdout
            q.iloc[:90].to_parquet(root/"a.parquet",index=False)
            q.iloc[90:].to_parquet(root/"b.parquet",index=False)
            loader=MinuteParquetPanel(root,t[0],Path(d)/"cache")
            data=loader.load(root,"2020-01-01T04:00Z")
            self.assertEqual(len(data),3)
            np.testing.assert_allclose(data["close"]["BTCUSDT"],[159.,219.,np.nan],equal_nan=True)
            np.testing.assert_allclose(data["quote_volume"]["BTCUSDT"],[60,60,np.nan],equal_nan=True)
            pd.testing.assert_frame_equal(data,loader.load(root,"2020-01-01T04:00Z"))

if __name__=="__main__": unittest.main()
