import unittest,math
import numpy as np
from rabita.model import Problem
from rabita.plan import case
from rabita.v6model import search_new,solve
from test_core import fixture,CFG
class V6(unittest.TestCase):
    def test_exact_same_universe(self):
        for n in (10,25,50):
            for s in range(4):
                c=case(dict(CFG,train_shocks=16,test_shocks=32),'screen','US_FDIC','2025-06-30',n,s,{'degree':4},40,['no_pool','dense_warm','dense_bound','adaptive_bound'])
                c['shadow']=True;o=solve(fixture(),c);a={x['method']:x for x in o['results']};self.assertEqual(a['dense_warm']['groups'],a['dense_bound']['groups']);self.assertEqual(a['dense_bound']['candidate_attempts'],a['dense_bound']['search_calls']+a['dense_bound']['pruned_candidates'])
    def test_robust_and_strategy(self):
        c=case(dict(CFG,train_shocks=16,test_shocks=32),'mechanism','US_FDIC','2025-06-30',10,3,{'noise':.15},12,['no_pool','dense_bound','dense_bound_robust']);o=solve(fixture(),c)
        self.assertTrue(o['strategy']);self.assertTrue(all(len(x['grid_train_gain_asset_bp'])==21 for x in o['strategy']));self.assertTrue(all(abs(math.fsum(x['comp']))<=1e-10 for x in o['results']))
