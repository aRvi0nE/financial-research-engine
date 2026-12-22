"""Per-asset implementation of the generic hierarchical panel interface."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from research.general.pipeline import ExecutionBlocked
from research.general.ledger_checkpoints import RepresentativeCheckpoints,identity,write_json
from research.general.perpetual_sleeves import funding_arrays,first_funding_indices,phase_returns
from research.general.perpetual_native import replay_pairs_native
from research.general.asset_pair_native import filled_intervals,aggregate_targets,replay_asset
from .btc_residual import ExecutionFeatures, ResidualPerpetualLedger


@dataclass(frozen=True)
class ResidualAssetPortfolios:
    study: object
    settings: object

    def roster(self,discovery):
        if not len(discovery): return ()
        if "universe_eligible" not in discovery.columns.get_level_values(0):
            raise ValueError("Per-asset study requires original all-symbol membership flags.")
        u=self.study.universe(discovery)
        days=u.index
        return tuple(s for s in u if s!=self.study.benchmark and s in discovery["close"] and
                     self.study.eligible_at(u,s,days).any())

    def partition(self,data,symbol):
        # Never rank only BTC and this asset. The loader's original
        # all-instrument prior-volume membership flags are mandatory.
        if ("universe_eligible",symbol) not in data:
            raise ValueError("Missing original all-symbol membership for "+symbol)
        fields=[c for c in data.columns if c[1] in (symbol,self.study.benchmark)]
        return data.loc[:,fields]

    def selection_prefix(self,data,symbol):
        # New listings did not exist in 2020. Start their own research
        # chronology at the first positive paired close, not the global
        # archive start (which would put calibration before listing).
        price=data["close"].loc[:,[self.study.benchmark,symbol]]
        valid=(price.notna()&(price>0)).all(axis=1).to_numpy()
        if not valid.any(): return data.iloc[:0]
        return data.iloc[int(np.argmax(valid)):]

    def phase_context(self,data,start,end):
        return ResidualPerpetualLedger(self.study,self.settings,1)._funding(data.index[0],end)

    def prepare_phase(self,data,symbol,tracks,start,end,context,out):
        return ResidualAssetPhase(self.study,self.settings,data,symbol,tracks,start,end,context,out)


class ResidualAssetPhase:
    def __init__(self,study,settings,data,symbol,tracks,start,end,q,out):
        self.study=study;self.settings=settings;self.start=start;self.end=end
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.data=data.loc[:end].copy(deep=False)
        self.data.index=self.data.index.as_unit("ns")
        self.symbols=[study.benchmark,symbol]
        self.symbol=symbol
        self.reps=[]
        for contrast,fit in tracks.items():
            side={"bullish_vs_zero":1,"bearish_vs_zero":-1}[contrast]
            self.reps.extend((f"{contrast}|{r}|{c}",r,fit.bank[c]["value"],side) for r,c in fit.representatives)
        self.labels=tuple(x[0] for x in self.reps)
        if not self.labels: raise ValueError("Asset without confirmed signals.")
        self.sides=[x[3] for x in self.reps]
        self.ix=pd.date_range(start+study.base_step,end,freq=study.base_step).as_unit("ns")
        self.days=pd.date_range(start+pd.Timedelta(days=1),end,freq="D")
        if len(self.ix)<2 or not self.ix.isin(self.data.index).all():
            raise ExecutionBlocked("Missing native-bar phase clock.")
        self.prices=self.data["close"].loc[:,self.symbols].reindex(self.ix).to_numpy(float)
        self.zero=self.data["quote_volume"].loc[:,self.symbols].reindex(self.ix).eq(0).to_numpy()
        q=q[q.symbol.isin(self.symbols)]
        if not set(self.symbols)<=set(q.symbol):
            raise ExecutionBlocked(f"No historical funding for one or both legs of {symbol}.")
        self.rate,self.seen,self.fresh=funding_arrays(q,self.ix,self.symbols,frequency=study.base_frequency)
        self.first=first_funding_indices(q,self.ix,self.symbols)
        d=study.delisting(symbol)
        self.deadline=int(self.ix.searchsorted(d.deadline)) if d else len(self.ix)
        self.valid=(np.isfinite(self.prices)&(self.prices>0)).all(axis=1)
        self.universe=study.universe(self.data)
        self.intervals=None
        self.individual_frame=None
        # Exact funding, code, data, frozen representative and phase identity.
        # Derive from the enclosing manifest rather than re-hashing every pair
        # over the entire history. In isolated tests, hash the supplied panel.
        manifest_path=next((p/"manifest.json" for p in self.out.parents if (p/"manifest.json").is_file()),None)
        if manifest_path:
            manifest=json.loads(manifest_path.read_text())
            data_hash=manifest["data_hash"];code=manifest["code"]
        else:
            from research.general.resource_arrays import panel_digest
            from research.general.pipeline import _scope_identity
            data_hash=panel_digest(self.data);code=_scope_identity(None)
        import platform
        self.phase=dict(model="net_asset_pair_v1",data_hash=data_hash,code=code,symbol=symbol,
                        versions=[platform.python_version(),np.__version__,pd.__version__],
                        start=str(start),end=str(end),study=asdict(study),settings=asdict(settings),
                        reps=self.reps,funding=hashlib.sha256(pd.util.hash_pandas_object(q,index=True).to_numpy().tobytes()).hexdigest())
        write_json(self.out/"phase_identity.json",self.phase)
        self.local=RepresentativeCheckpoints(self.out,self.phase,self.days)
        from research.general.runtime import current
        runtime=current()
        self.persistent=None
        if runtime is not None and runtime.checkpoints is not None:
            # Separate P&L cache; only exact identity matches, including
            # funding content and code. Checkpoint hashes guard all ledgers.
            path=runtime.checkpoints.root/"asset_execution"/identity(self.phase)
            self.persistent=RepresentativeCheckpoints(path,self.phase,self.days)

    def _read(self,label):
        cached=self.local.read(label)
        if cached is None and self.persistent is not None:
            cached=self.persistent.read(label)
            if cached is not None: self.local.write(label,*cached)
        return cached

    def _write(self,label,series,details):
        self.local.write(label,series,details)
        if self.persistent is not None: self.persistent.write(label,series,details)

    def _intents(self):
        # Keep one feature bank per representation in memory. Sort for
        # lookback reuse, restore frozen representative order on output.
        features=None
        order=sorted(range(len(self.reps)),key=lambda j:(self.reps[j][1],int(self.reps[j][2]["lookback_bars"])))
        for j in order:
            label,r,params,side=self.reps[j]
            if features is None or features.r!=r:
                features=ExecutionFeatures(self.study,self.data,r,self.ix,[self.symbol],self.universe)
            ev,active,beta=features.intents(params,side)
            yield j,label,side,ev,active,beta

    def _build(self,individual):
        # Only sparse actual holding intervals are retained across candidates.
        iv=[None]*len(self.labels);daily={};reports={}
        for j,label,side,ev,active,beta in self._intents():
            iv[j]=filled_intervals(ev[:,0],active[:,0],beta[:,0],self.valid,
                                    max(self.first),len(self.ix)-2,self.deadline)
            if individual:
                cached=self._read(label)
                if cached is None:
                    curve,detail=replay_pairs_native(self.prices,ev,active,beta,
                        self.rate,self.seen,self.fresh,side,1,self.settings.cost,self.settings.maintenance_fraction,
                        close_before_boundary=True,frequency=self.study.base_frequency,first_funding=self.first,
                        delisting_indices=[self.deadline],symbols=self.symbols,index=self.ix,zero_volume=self.zero,
                        allow_missing_funding_price_proxy=self.settings.allow_missing_funding_price_proxy)
                    series=phase_returns(curve,self.ix,self.start,self.end)
                    self._write(label,series,detail)
                else: series,detail=cached
                daily[label]=series;reports[label]=detail
                print(f"      {self.symbol}: standalone {len(daily)}/{len(self.labels)} {label}",flush=True)
        self.intervals=iv
        if individual:
            if not any(d["entries"] for d in reports.values()):
                write_json(self.out/"signal_ledger_summary.json",[dict(signal=s,**reports[s]) for s in self.labels])
                raise ExecutionBlocked("No executable standalone training entries.")
            self.individual_frame=pd.DataFrame({s:daily[s] for s in self.labels})
            self.individual_frame.to_csv(self.out/"signal_daily_returns.csv")
            write_json(self.out/"signal_ledger_summary.json",[dict(signal=s,**reports[s]) for s in self.labels])

    def individual(self):
        if self.individual_frame is None:
            cached={label:self._read(label) for label in self.labels}
            if all(result is not None for result in cached.values()):
                reports={label:result[1] for label,result in cached.items()}
                write_json(self.out/"signal_ledger_summary.json",[dict(signal=s,**reports[s]) for s in self.labels])
                if not any(d["entries"] for d in reports.values()):
                    raise ExecutionBlocked("No executable standalone training entries.")
                self.individual_frame=pd.DataFrame({s:cached[s][0] for s in self.labels})
                self.individual_frame.to_csv(self.out/"signal_daily_returns.csv")
                print(f"      {self.symbol}: recovered all {len(self.labels)} standalone ledgers",flush=True)
            else:
                self._build(individual=True)
        return self.individual_frame

    def combined(self,policies):
        daily={};reports={}
        for name,w in policies.items():
            w=np.asarray(w,float)
            if w.shape!=(len(self.labels),) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
                raise ValueError("Invalid frozen signal combination.")
            key="combined:"+identity(dict(weights=w.tolist(),labels=self.labels))
            cached=self._read(key)
            if cached is None:
                if self.intervals is None: self._build(individual=False)
                target=aggregate_targets(len(self.ix),self.intervals,self.sides,w)
                curve,detail=replay_asset(self.prices,target,self.rate,self.seen,self.fresh,self.zero,
                                          self.first,self.deadline,self.settings,self.ix,self.symbols,self.study.base_frequency)
                detail["signal_weights"]=w.tolist()
                detail["signal_labels"]=list(self.labels)
                detail["mean_abs_target_exposure"]=float(np.abs(target).sum(axis=1).mean())
                detail["active_target_fraction"]=float(np.any(target!=0,axis=1).mean())
                series=phase_returns(curve,self.ix,self.start,self.end)
                self._write(key,series,detail)
            else: series,detail=cached
            daily[name]=series;reports[name]=detail
        frame=pd.DataFrame(daily)
        frame.to_csv(self.out/"combined_daily_returns.csv")
        write_json(self.out/"combined_ledger_summary.json",reports)
        return frame
