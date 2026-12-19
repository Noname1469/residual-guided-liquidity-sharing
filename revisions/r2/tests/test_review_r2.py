import unittest
from fractions import Fraction as F
import numpy as np
from rabita.model import Problem
from rabita.numerics import mean_change,exact_coalition
from experiment.information_audit import example

class ReviewR2(unittest.TestCase):
    def problem(self):
        p=Problem.__new__(Problem);p.n=2;p.eq=np.ones(2);p.case={'comp_cap':1.,'settlement':'nash'};return p
    def test_negative_half_ulp_not_rounded_into_feasibility(self):
        p=self.problem();u=np.array([[np.nextafter(2.,0.),2.],[2.,2.]]);b=np.full((2,2),2.)
        self.assertFalse(p.compensation([(0,1)],u,{'u':b})[0]);self.assertEqual(F(float(mean_change(u,b)[0])),-F(1,9007199254740992))
    def test_zero_and_positive_boundaries(self):
        for x in [2.,np.nextafter(2.,np.inf)]:
            p=self.problem();u=np.array([[x,2.],[2.,2.]]);self.assertTrue(p.compensation([(0,1)],u,{'u':np.full((2,2),2.)})[0])
    def test_exact_surplus_neighbours_and_scale(self):
        for scale in [1e-12,1.,1e12]:
            for direction in [-np.inf,0.,np.inf]:
                p=self.problem();b=np.full((2,2),2*scale);u=b.copy()
                if direction:u[0,0]=np.nextafter(b[0,0],direction)
                _,s=exact_coalition(u,b,np.array([0,1]),np.ones(2))
                self.assertEqual(p.compensation([(0,1)],u,{'u':b})[0],s>=0)
    def test_verified_cap_example_and_cash_conservation(self):
        x=example();self.assertLess(x['naive_fixed_amount_min_resource'],0)
        self.assertLess(x['executed']['moved'][0],x['planned']['moved'][0]);self.assertGreater(x['executed']['sent'][0][1],x['planned']['sent'][0][1])
