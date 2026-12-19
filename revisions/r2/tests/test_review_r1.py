import unittest
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np
from scipy.sparse import csr_matrix
from rabita.model import Problem
from rabita.v6model import search_new,evaluate
from rabita.plan import case
from test_core import fixture,CFG
from experiment.compare import run_search,lower_clearing,METHODS

def example(which=1):
    p=Problem.__new__(Problem);p.n=4;p.reference=False
    p.b=np.array([1.,2.,2.,2.] if which==1 else [1.,1.,1.,1.]);p.den=float(p.b.sum())
    p.obs_train=np.array([[3.,1.,3.,1.]] if which==1 else [[2.,0.,1.3,.5]])
    a=np.zeros((4,4));a[2,0]=.5 if which==1 else 0
    if which==2:a[1,2]=.9
    p.P=csr_matrix(a);p.ext=1-a.sum(axis=1);p.eq=np.array([10,1.1,10,2]) if which==1 else np.ones(4)*10
    p.case={'distress':2.,'fee':.1 if which==1 else 0.,'transfer_cap':.6,'comp_cap':1.,'settlement':'nash'}
    p.trainbase=p.base(p.obs_train);return p

def value(p,gs):
    e=p.obs_train.copy();fee=np.zeros(1)
    for g in gs:
        ix,de,co,_=p.movement(g,p.obs_train,p.obs_train,p.trainbase['incoming']);e[:,ix]+=de;fee+=co
    v=evaluate(p,gs,e,fee,p.trainbase['p'],p.P.T.tocsr(),False)
    gain=(np.maximum(e+v['inc']-v['p'],0)-2*(p.b-v['p'])-p.trainbase['u']).mean(axis=0)
    return v,gain

class ReviewR1(unittest.TestCase):
    def test_entire_partition_rejects_reviewer_addition(self):
        p=example();a,_=value(p,[(0,1)]);b,gain=value(p,[(0,1),(2,3)])
        self.assertTrue(a['ir']);self.assertFalse(b['ir']);self.assertAlmostEqual(gain[0],-1.15)
    def test_actual_batch_search_keeps_feasible_first_pair(self):
        # A controlled proposal stream forces a batch commitment before the harmful addition.
        pool=[((0,1),'review')]*4+[((2,3),'review')]*4
        for method in ('dense_warm','dense_bound'):
            with patch('rabita.v6model.candidates',return_value=pool):
                gs,comp,obj=search_new(example(),method,8,shadow=True,finalize=False)
            self.assertEqual(gs,[(0,1)]);self.assertAlmostEqual(comp[0],1.1)
    def test_refusal_counterexample_remains_visible(self):
        p=example(2);one,g1=value(p,[(0,1)]);both,g2=value(p,[(0,1),(2,3)])
        self.assertTrue(both['ir']);self.assertAlmostEqual((g1+one['comp'])[2]-(g2+both['comp'])[2],.3)
    def test_final_settlements_are_recomputed(self):
        p=example();p.eq[1]=2
        one,_=value(p,[(0,1)]);both,_=value(p,[(0,1),(2,3)])
        self.assertTrue(both['ir']);self.assertNotEqual(float(one['comp'][0]),float(both['comp'][0]))
    def test_directed_lower_vs_exact_rational_iterates(self):
        for ss in range(12):
            rr=np.random.default_rng(ss);p=example();mat=rr.uniform(0,.15,(4,4));np.fill_diagonal(mat,0);p.P=csr_matrix(mat)
            e=rr.uniform(0,2,(2,4));steps=6;lower=lower_clearing(p,e,steps)
            z=[[F(0)]*4 for _ in range(2)]
            for _ in range(steps):z=[[min(F(float(p.b[i])),F(float(e[s,i]))+sum(F(float(mat[j,i]))*z[s][j] for j in range(4))) for i in range(4)] for s in range(2)]
            for s in range(2):
                for i in range(4):self.assertLessEqual(F(float(lower[s,i])),z[s][i])
    def test_four_variants_and_legacy_match_small_search(self):
        for noise in (0.,.15):
            for seed in range(3):
                c=case(dict(CFG,train_shocks=8,test_shocks=16),'r1_test','US_FDIC','2025-06-30',10,8100000+seed,{'degree':3,'noise':noise},24,['dense_warm'])
                p=Problem(fixture(),c,8,16);expected=search_new(p,'dense_warm',24,finalize=False)
                for method in METHODS:
                    x=run_search(p,method,24,diagnostics=True,shadow=True)
                    self.assertEqual(x['groups'],[list(g) for g in expected[0]]);self.assertFalse(x['correctness_failures']);self.assertAlmostEqual(x['train_objective'],expected[2])
                    np.testing.assert_allclose(x['comp'],expected[1],rtol=0,atol=1e-8)
    def test_initial_transfer_cap_identity_truthful(self):
        p=example();q=p.trainbase['p'];ix,de,fee,m=p.movement((0,1),p.obs_train,p.obs_train,p.trainbase['incoming'])
        capped=np.minimum(np.maximum(de,0),p.b[ix]-q[:,ix]).sum(axis=1)
        np.testing.assert_allclose(capped,m,atol=1e-14)
