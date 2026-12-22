import json
from pathlib import Path
import tempfile
import unittest
import importlib.util

import numpy as np
import pandas as pd

from pair_discovery import (PairScreenSpec, aggregate_prices, correlation_tables,
                            holm, longest_joint_run, _test_pair, run_pair_discovery)
from research.general.panel_data import UniverseScreen

HAS_STATSMODELS = importlib.util.find_spec('statsmodels') is not None


class PairDiscoveryTests(unittest.TestCase):
    def test_holm_counts_untested_family_and_handles_empty(self):
        np.testing.assert_allclose(holm([.03,.001,.2], 5), [.12,.005,.6])
        self.assertEqual(len(holm([],0)), 0)

    def test_gaps_do_not_form_returns_or_eg_segments(self):
        ix=pd.date_range('2020-01-01',periods=8,freq='1h',tz='UTC')
        prices=pd.DataFrame({'A':[1,2,3,np.nan,5,6,7,8], 'B':range(1,9)},index=ix)
        panel=pd.concat({'close':prices},axis=1)
        aggregated=aggregate_prices(panel,'1h','2h')
        self.assertTrue(pd.isna(aggregated.loc[ix[4],'A'])) # incomplete 2h bar
        _, count=correlation_tables(np.log(prices),2)
        self.assertEqual(count.loc['A','B'],5)
        self.assertEqual(longest_joint_run(prices.to_numpy()),slice(4,8))
        self.assertEqual(longest_joint_run(np.array([[1.,1.],[np.nan,1.],[2.,2.]])),slice(2,3))

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_known_cointegrated_and_independent_random_walks(self):
        rng=np.random.default_rng(42); n=3000
        x=rng.normal(0,.01,n).cumsum(); y=1.2*x+rng.normal(0,.003,n)
        z=rng.normal(0,.01,n).cumsum()
        ix=pd.date_range('2020-01-01',periods=n,freq='4h',tz='UTC')
        spec=PairScreenSpec('4h',.6,90,6,.05,2/3,84)
        linked=_test_pair((('A','B'),np.c_[x,y],ix,spec,None,None))
        different=_test_pair((('A','C'),np.c_[x,z],ix,spec,None,None))
        self.assertEqual(linked['status'],'TESTED'); self.assertTrue(linked['i1_compatible'])
        self.assertLess(linked['p_pair'],.001); self.assertGreater(different['p_pair'],.05)
        correlated_rw=x+.35*z
        self.assertGreater(np.corrcoef(np.diff(x),np.diff(correlated_rw))[0,1],.9)
        not_coint=_test_pair((('A','D'),np.c_[x,correlated_rw],ix,spec,None,None))
        self.assertGreater(not_coint['p_pair'],.05)
        confirm=_test_pair((('A','B'),np.c_[x,y],ix,spec,linked['orientation'],(linked['intercept'],linked['beta'])))
        self.assertEqual(confirm['orientation'],linked['orientation'])
        self.assertEqual(confirm['p_pair'],confirm['p_raw'])
        self.assertTrue(np.isfinite(confirm['frozen_spread_adf_p']))
        # Fragmented data are not concatenated into an artificial sample.
        values=np.c_[x,y]; values[::200]=np.nan
        bad=_test_pair((('A','B'),values,ix,spec,None,None))
        self.assertEqual(bad['status'],'INSUFFICIENT_CONTIGUOUS_HISTORY')

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_parallel_matches_serial(self):
        from pair_discovery import _test_candidates
        from research.general.runtime import runtime
        rng=np.random.default_rng(42); n=1200
        x=rng.normal(0,.01,n).cumsum(); y=x+rng.normal(0,.003,n)
        z=rng.normal(0,.01,n).cumsum()
        p=pd.DataFrame({'A':x,'B':y,'C':z},index=pd.date_range('2020-01-01',periods=n,freq='4h',tz='UTC'))
        plans=[(('A','B'),None,None),(('A','C'),None,None)]
        spec=PairScreenSpec('4h',.60,90,6,.05,2/3,84)
        serial=_test_candidates(p,plans,spec,3,'serial')
        with runtime(2,share=False):
            parallel=_test_candidates(p,plans,spec,3,'parallel')
        pd.testing.assert_frame_equal(serial,parallel,rtol=1e-10,atol=1e-12)

    @unittest.skipUnless(HAS_STATSMODELS,'optional statsmodels dependency')
    def test_full_screen_and_cutoff(self):
        rng=np.random.default_rng(123); ix=pd.date_range('2020-01-02','2025-07-04',freq='1D',tz='UTC')
        n=len(ix); x=rng.normal(0,.01,n).cumsum(); y=1.2*x+rng.normal(0,.002,n)
        z=rng.normal(0,.01,n).cumsum()
        prices=pd.DataFrame(np.exp(np.c_[x,y,z]),index=ix,columns=['A','B','C'])
        panel=pd.concat({'close':prices,'quote_volume':prices*0+100,
                         'universe_eligible':pd.DataFrame(True,index=ix,columns=['B','C'])},axis=1)
        class Loader:
            frequency='1d'; screen=UniverseScreen('A',30,2,.85,'1d'); delistings=()
            def load(self,source,cutoff): return panel.loc[panel.index<cutoff]
        spec=PairScreenSpec('1d',.6,90,2,.05,2/3,84)
        with tempfile.TemporaryDirectory() as d:
            out=run_pair_discovery(data='unused',loader=Loader(),cutoff='2025-07-03T00:00:00Z',spec=spec,output_dir=d)
            summary=json.loads((out/'summary.json').read_text()); manifest=json.loads((out/'manifest.json').read_text())
            self.assertEqual(summary['status'],'COMPLETE'); self.assertFalse(summary['holdout_evaluated'])
            self.assertEqual(len(summary['folds']),3)
            self.assertLess(pd.Timestamp(manifest['development_end']),pd.Timestamp(manifest['exclusive_cutoff']))
            for i,fold in enumerate(summary['folds'],1):
                f=out/f'fold_{i:02d}'
                self.assertEqual(fold['possible_pairs'],3)
                self.assertEqual(fold['correlation_passes'],1)
                self.assertTrue((f/'return_correlation.png').exists())
                table=pd.read_csv(f/'confirmation_cointegration.csv')
                self.assertTrue(set(zip(table.asset_a,table.asset_b)) <= {('A','B')})
            self.assertGreaterEqual(summary['unique_confirmed_pairs'],1)
            # No correlation passes: stop cleanly, write empty confirmation files.
            strict=PairScreenSpec('1d',.999999,90,2,.05,2/3,84)
            empty=run_pair_discovery(data='unused',loader=Loader(),cutoff='2025-07-03T00:00:00Z',spec=strict,output_dir=d)
            self.assertEqual(json.loads((empty/'summary.json').read_text())['unique_confirmed_pairs'],0)
            # Refuse a loader that leaks even a single cutoff row.
            class BadLoader(Loader):
                def load(self,source,cutoff): return panel
            with self.assertRaisesRegex(ValueError,'Holdout exposure'):
                run_pair_discovery(data='unused',loader=BadLoader(),cutoff='2025-07-03T00:00:00Z',spec=spec,output_dir=d)

if __name__=='__main__': unittest.main()
