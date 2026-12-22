"""Import completed side-independent selection stages from the audited pre-memory run.

This is a one-time migration utility, NOT a research runner. It does not
execute a strategy, change research gates, or import returns/weights. The
current run's already-hashed manifest must match the old development panel.
"""
import argparse
import ast
from dataclasses import asdict,replace
import hashlib
import json
import math
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from research.general.checkpoints import Checkpoints
from research.general.pipeline import _scope_identity,schedule
from research.general.selection_pipeline import PanelAdapter,_entries,_passed
from research.general.parameter_refinement import coarse_configs,neighborhood_plan
from research.general.holding_horizons import horizon_grid
from research.general.selection_reuse import equal,normal,read

# Exactly the ordinary multiresolution release -> memory/recovery patch.
# No unrelated source changes are accepted by the migration.
AUDITED_CHANGES = {
    'research/general/checkpoints.py': (None, '00a6d0ba02c51cf556eb63f39d53611a63ab26303f9c0b2dfb2f35c91b534b87'),
    'research/general/panel_data.py': ('15bf27f093b74cdeedc85fcbda818f72bca11f3328509200ab21958ecd03066c', '22857cd31d5fd61a5e4f8ea8db40336a3aa0fef4c10f9bb0da7fefd2fe1d2b62'),
    'research/general/perpetual_sleeves.py': ('ebe3a74952a8ecefcf05fd8cef1a8b79464278e0a33f7af1dc6ce8f834d59856', '939d0d926bb863b91a5cc4c42ba77c44846e8f168e62477730483c6a202cd3f1'),
    'research/general/pipeline.py': ('95da7084851378768e81944c5b5c45d7a85bc5fa1eac768acb381e9df06db3a4', '150e44f052231849bfc02559456c7d8f651e3929bbc3e89f66746cc27fbd9e80'),
    'research/general/resource_arrays.py': (None, 'bb213668ca0d2545c99f26cf5bf85e61823b6b588c6bc466046ab1563c850f3b'),
    'research/general/runtime.py': ('5784c0068da58b39450a1efc6fcf211915fcee22fe1e5ae03e0a1521fd4ec1cd', '501776b2dad752e1e5c97560b5fc3a03eccccb9297fddfcd8ff845a7371809cf'),
    'research/general/selection_pipeline.py': ('9536f656006a421b103d53085c56323f2045a7beaaa09028eeaf0f6f2f7f7cda', '1d3b4ef53c0ccc0579f52fb5ea8b28aab12bd67f1f5e2b06eeaad2600ce6a715'),
    'strategies/btc_residual.py': ('eb9efedd9667612e3151196f55052fc4ba401a5b8e75b7cffa61ac2d8f7c6347', 'b58bb7ef4e491a75f654a2d6382e06ab2774a9ed998cb9dd3fadfa008fe63766'),
}


def verify_code(old,new):
    for key in set(old)|set(new):
        pair=(old.get(key),new.get(key))
        if pair[0]!=pair[1] and AUDITED_CHANGES.get(key)!=pair:
            raise ValueError(f"Unaudited research code change: {key}")


def verify_run(old,new,protocol,strategy,execution):
    for key in ('version','data_hash','exclusive_cutoff','development_start','development_end','rows',
                'instrument_kind','protocol','strategy','holdout_evaluated','execution'):
        equal(old[key],new[key],key)
    equal(new['holdout_evaluated'],False,'development only')
    equal(new['protocol'],asdict(protocol),'current config protocol')
    equal(new['strategy'],dict(name=strategy.name,version=strategy.version,axes=strategy.study.axes,
          refinement=asdict(strategy.refinement),panel=strategy.identity),'current config strategy')
    equal(new['execution'],execution.manifest(),'current config execution')
    equal(new['code'],_scope_identity(None),'current code manifest')
    verify_code(old['code'],new['code'])
    if not new.get('runtime',{}).get('shared_computations'): raise ValueError('Current run has shared computations disabled')


def cache_path(loader,source,boundary):
    from research.general.panel_data import CACHE_READER_REVISION
    root=Path(source).expanduser(); files=sorted(root.rglob('*.parquet'))
    if not files: raise ValueError('No source parquet files')
    fp=dict(source=str(root.resolve()),start=str(loader.start),cutoff=str(boundary),frequency=loader.frequency,
            screen=asdict(loader.screen) if loader.screen else None,reader=CACHE_READER_REVISION,
            files=[(str(p.relative_to(root)),p.stat().st_size,p.stat().st_mtime_ns) for p in files])
    key=hashlib.sha256(json.dumps(fp,sort_keys=True).encode()).hexdigest()
    return Path(loader.cache_dir).expanduser()/f'panel_{loader.minutes}min_development_{key}.parquet'


def cache_schema(path,clock):
    """Only read the index column and schema; not the cached prices."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    r=pq.ParquetFile(path); schema=r.schema_arrow; meta=schema.pandas_metadata
    name=meta['index_columns'][0]
    actual=pd.DatetimeIndex(r.read(columns=[name],use_threads=False).column(0).to_pandas())
    if not actual.equals(clock): raise ValueError('Cached clock mismatch')
    fields=[f for f in schema if f.name!=name]
    labels=[ast.literal_eval(f.name) for f in fields]
    dtypes=['float64' if pa.types.is_float64(f.type) else 'bool' if pa.types.is_boolean(f.type) else None for f in fields]
    if None in dtypes or len(set(labels))!=len(labels): raise ValueError('Unexpected cached panel schema')
    return labels,dtypes


def shared_scope(manifest,protocol,strategy,columns,dtypes):
    # Mirror the exact key in the unmodified running engine. The command
    # deliberately lives outside research/strategies so no code key changes.
    spec=asdict(protocol);spec.pop('required_contrasts')
    obj=dict(data_hash=manifest['data_hash'],columns=columns,dtypes=dtypes,
             cutoff=str(pd.Timestamp(manifest['exclusive_cutoff'])),provider=strategy.study.shared_selection_identity(),
             study_type=type(strategy.study).__module__+'.'+type(strategy.study).__qualname__,
             identity={k:v for k,v in strategy.identity.items() if k!='side'},
             strategy_version=strategy.version,refinement=asdict(strategy.refinement),protocol=spec,code=manifest['code'])
    if obj['provider'] is None: raise ValueError('Provider not shareable')
    return hashlib.sha256(json.dumps(obj,default=str,sort_keys=True).encode()).hexdigest()


def calibration(folder,p,adapter,summary,clock):
    plan=read(folder/'horizon_plan.json'); equal(plan,summary['horizon_plan'],'horizon plan')
    start,end=clock[0],clock[-1]
    cut=(start+(end-start)*p.discovery_fraction).normalize()
    calibration_end=(start+(cut-start)*p.calibration_fraction).normalize()
    equal(plan['calibration_exclusive_end'],calibration_end.isoformat(),'calibration cutoff')
    equal(plan['discovery_exclusive_end'],cut.isoformat(),'discovery cutoff')
    equal(plan['minimum_block_days'],p.block_days,'minimum block days')
    equal(plan['calibration_fraction'],p.calibration_fraction,'calibration fraction')
    t=pd.read_csv(folder/'holding_time_calibration.csv',float_precision='round_trip')
    configs={f'0/{c}':v for c,v in coarse_configs(adapter.grids[0].study).items()}
    reps=adapter.representations; contrasts=p.joint_refinement_contrasts
    expected=[(r,k,c) for r in reps for k in contrasts for c in configs]
    equal(list(t[['representation','contrast','candidate_id']].itertuples(index=False,name=None)),expected,'calibration rows')
    records=t.astype(object).where(t.notna(),None).to_dict('records')
    own={k:{} for k in contrasts};details=plan['by_track']
    for row in records:
        for k,v in configs[row['candidate_id']].items(): equal(row[k],v,'calibration parameters')
        equal(row['entries'],row['completed']+row['censored'],'duration counts')
        equal(row['used_for_horizon_plan'],row['completed']>=2 and row['km_p50_hours'] is not None,'duration eligibility')
    for r in reps:
        for k in contrasts:
            values=[a['km_p50_hours'] for a in records if a['representation']==r and a['contrast']==k and a['used_for_horizon_plan']]
            hs,stats=horizon_grid(values,r)
            saved=details[k][r]
            equal(saved['horizons'],list(hs),'calibrated horizons')
            equal(saved['excluded_candidates'],len(configs)-len(values),'excluded calibration candidates')
            if stats is not None:
                for name,val in stats.items(): np.testing.assert_allclose(saved['quantiles'][name],val,rtol=1e-14,atol=1e-14)
            else: equal(saved['quantiles'],None,'unidentified quantiles')
            own[k][r]=hs
    union={r:tuple(sorted({h for k in contrasts for h in own[k][r]},key=pd.Timedelta)) for r in reps}
    equal(plan['joint_horizons'],union,'joint horizons')
    all_h=tuple(sorted({h for hs in union.values() for h in hs},key=pd.Timedelta))
    block=max(p.block_days,math.ceil(2*max(map(pd.Timedelta,all_h))/pd.Timedelta('1d'))) if all_h else p.block_days
    equal(block,plan['effective_block_days'],'effective block length')
    equal(summary['confirmation_start'],(cut+pd.Timedelta(days=block)).isoformat(),'confirmation start')
    return records,own,union,all_h,block,details


def inference(folder,name,plan,p,summary,key):
    # Round-trip floating point parsing, restore the original empty tested
    # reason strings, and validate the ENTIRE globally adjusted family.
    t=pd.read_csv(folder/name,float_precision='round_trip')
    columns=['representation','candidate_id','future_window','contrast']
    equal(list(t[columns].itertuples(index=False,name=None)),[(r,c,h,z) for r,c,h in plan for z in p.contrasts],name+' family')
    tested=t.status.eq('TESTED')
    if not t.status.isin(['TESTED','NOT_TESTABLE']).all() or not t.significant_positive.isin([True,False]).all(): raise ValueError('Invalid inference status')
    z=t.loc[tested]
    if not np.isfinite(z[['statistic','adjusted_p','effect_pct']]).all().all() or not z.adjusted_p.between(0,1).all(): raise ValueError('Invalid inference statistics')
    if not np.array_equal(t.significant_positive.to_numpy(bool),(tested&(t.statistic>0)&(t.adjusted_p<p.alpha)).to_numpy()): raise ValueError('Invalid significance gate')
    equal(summary[key]['tested_comparisons'],int(tested.sum()),name+' tested count')
    equal(summary[key]['planned_comparisons'],len(t),name+' planned count')
    t['reason']=pd.Series(np.where(tested,'',t.reason),index=t.index)
    if t.reason.isna().any(): raise ValueError('Invalid missing reason')
    t.attrs.update(summary[key]);return t


def fold_stages(folder,p,strategy,clock,summary):
    adapter=PanelAdapter(strategy,p); holding=calibration(folder,p,adapter,summary,clock)
    _,own,union,all_h,block,_=holding
    p=replace(p,horizons=all_h,block_days=block,holding_time_horizons=False)
    adapter=PanelAdapter(strategy,p,union);g=adapter.grids[0]
    configs=coarse_configs(g.study)
    coarse={f'0/{c}':item for c,item in _entries(g,configs).items()}
    equal(read(folder/'coarse_parameters.json'),coarse,'coarse bank')
    coarse_plan=[(r,f'0/{c}',h) for r in adapter.representations for c in configs for h in union[r]]
    discovery=inference(folder,'discovery.csv',coarse_plan,p,summary,'discovery_family')
    def restricted(contrast):
        gate=_passed(discovery,replace(p,required_contrasts=(contrast,)))
        allowed={(r,h) for r,hs in own[contrast].items() for h in hs}
        gate['significant_positive'] &= np.array([(r,h) in allowed for r,h in gate[['representation','future_window']].itertuples(index=False,name=None)])
        return gate
    gates=[restricted(c) for c in p.joint_refinement_contrasts]
    keys=['representation','candidate_id','future_window']
    seeds=pd.concat(gates).groupby(keys,sort=False).significant_positive.any().reset_index()
    seeds['candidate_id']=seeds.candidate_id.str.split('/',n=1).str[1]
    _,fine,planned=neighborhood_plan(g.study,g.refinement,seeds,configs)
    bank={**coarse,**{f'0/{c}':item for c,item in _entries(g,fine).items()}}
    plan=[(r,f'0/{c}',h) for (r,h),ids in planned.items() for c in ids]
    equal(read(folder/'refinement_parameters.json'),bank,'refinement bank')
    plan_csv=pd.read_csv(folder/'refinement_plan.csv')
    equal(list(plan_csv[keys].itertuples(index=False,name=None)),plan,'frozen refinement plan')
    confirmed=inference(folder,'confirmation.csv',plan,p,summary,'confirmation_family')
    key=hashlib.sha256(json.dumps([plan,bank],default=str).encode()).hexdigest()
    return [('holding_time_calibration',None,holding),('discovery',None,discovery),('confirmation',key,confirmed)]


def diagnose_funding(path,clock,config):
    """Inspect coverage only, at the three blocked prospective entry bars."""
    import pyarrow.parquet as pq
    from research.general.perpetual_sleeves import read_funding,funding_arrays
    r=pq.ParquetFile(path)
    times=pd.DatetimeIndex(pd.to_datetime(['2020-10-12T13:50:00Z','2020-10-12T14:05:00Z'],utc=True)).as_unit('ns')
    if not times.isin(clock).all(): raise ValueError('Diagnostic date not in native clock')
    pos=clock.get_indexer(times); symbols=[config['strategy'].study.benchmark]
    flags={}
    offset=0
    for n in range(r.num_row_groups):
        end=offset+r.metadata.row_group(n).num_rows
        mask=(pos>=offset)&(pos<end)
        if mask.any():
            for field in r.schema_arrow.names:
                try: label=ast.literal_eval(field)
                except (ValueError,SyntaxError): continue
                if not isinstance(label,tuple) or label[0]!='universe_eligible': continue
                v=r.read_row_group(n,columns=[field],use_threads=False).column(0)
                for i in np.flatnonzero(mask):
                    if v[int(pos[i]-offset)].as_py():flags.setdefault(i,[]).append(label[1])
        offset=end
    for v in flags.values(): symbols.extend(v)
    symbols=list(dict.fromkeys(symbols))
    settings=config['execution'].ledger.settings
    q=read_funding(settings.funding_root,times[0]-pd.Timedelta(days=7),times[-1]+pd.Timedelta(days=7),settings.funding_timestamp_unit)
    _,_,fresh=funding_arrays(q,times,symbols,frequency=config['strategy'].study.base_frequency)
    for i,t in enumerate(times):
        bad=[s for j,s in enumerate(symbols) if (s==symbols[0] or s in flags.get(i,[])) and not fresh[i,j]]
        print(f'\n{t}: {len(flags.get(i,[]))} eligible alts; missing funding coverage: {bad}',flush=True)
        for s in bad:
            v=q[q.symbol.eq(s)].sort_values('funding_time')
            near=pd.concat([v[v.funding_time<=t].tail(3),v[v.funding_time>t].head(3)])
            print(s,near[['funding_time','interval_hours','rate']].to_string(index=False),sep='\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--source-run',required=True)
    parser.add_argument('--current-run');parser.add_argument('--checkpoint-dir',default='~/.cache/financial_research_engine/research_checkpoints')
    parser.add_argument('--diagnose-funding',action='store_true')
    args=parser.parse_args();source=Path(args.source_run);old=read(source/'manifest.json')
    tracks=runpy.run_path(args.config)['CONFIGS'];side=old['strategy']['panel']['side'];config=tracks[side]
    p=config['protocol'];strategy=config['strategy']
    if args.current_run: current=Path(args.current_run)
    else:
        candidates=[d for d in sorted(source.parent.glob('engine_v3_*'),reverse=True) if d!=source and (d/'manifest.json').is_file()]
        if not candidates: raise ValueError('No new same-track run manifest; run the patched engine first')
        current=candidates[0]
    new=read(current/'manifest.json');verify_run(old,new,p,strategy,config['execution'])
    print('Verified same development data hash and audited compatible code:',new['data_hash'],flush=True)
    boundary=pd.Timestamp(new['exclusive_cutoff']);loader=strategy.loader;step=pd.Timedelta(minutes=loader.minutes)
    clock=pd.date_range(loader.start+step,boundary,freq=step,inclusive='left',name='timestamp')
    equal(len(clock),new['rows'],'panel row count');equal(str(clock[0]),new['development_start'],'panel start');equal(str(clock[-1]),new['development_end'],'panel end')
    path=cache_path(loader,config['data'],boundary);columns,dtypes=cache_schema(path,clock)
    scope=shared_scope(new,p,strategy,columns,dtypes)
    summary=read(source/'summary.json');folds=schedule(clock,p)
    equal(summary['holdout_evaluated'],False,'summary holdout');equal(summary['exclusive_cutoff'],new['exclusive_cutoff'],'summary cutoff')
    equal(summary['fold_count'],len(folds),'fold count');equal(len(summary['folds']),len(folds),'fold summaries')
    all_stages=[]
    # Validate all stages BEFORE writing any checkpoint.
    for i,(_,_,a,b) in enumerate(folds,1):
        folder=source/f'fold_{i:02d}';report=read(folder/'fold_summary.json');s=read(folder/'selection_summary.json')
        equal(report,summary['folds'][i-1],'fold summary')
        for k,v in s.items(): equal(report[k],v,'selection summary '+k)
        for k,v in dict(fold=i,fit_real_end=str(clock[a-1]),evaluation_real_start=str(clock[a]),evaluation_real_end=str(clock[b-1])).items():equal(report[k],v,'fold boundary '+k)
        stages=fold_stages(folder,p,strategy,clock[:a],s)
        all_stages.extend((((scope,a),phase,extra),value,i) for phase,extra,value in stages)
    store=Checkpoints(args.checkpoint_dir)
    for key,value,i in all_stages:
        if store.path(key).exists():
            store.get(key);print(f'Fold {i} {key[1]}: existing verified checkpoint retained')
        else:
            store.put(key,value);print(f'Fold {i} {key[1]}: recovered')
    print('Done. Only selection-stage calculations imported. Existing execution blockers are unchanged.',flush=True)
    if args.diagnose_funding:diagnose_funding(path,clock,config)


if __name__=='__main__':main()
