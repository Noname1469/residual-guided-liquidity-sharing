"""R2: stable changes and exact feasibility signs near a rounding boundary.

Exact fallback concerns represented utility inputs, not exact network clearing.
It is not a certificate for the complete economic computation.
"""
from fractions import Fraction
import math
import numpy as np

def clearing_tolerance(b):
    value=1e-14*math.fsum(b)
    if not math.isfinite(value) or value<=0:raise ValueError('Unsupported clearing scale')
    return value

def mean_change(utility,baseline):
    u=np.asarray(utility,dtype=float);b=np.asarray(baseline,dtype=float)
    if u.shape!=b.shape or u.ndim!=2 or len(u)==0 or not np.isfinite(u).all() or not np.isfinite(b).all():
        raise ValueError('Invalid paired utility arrays')
    # fsum acts on signed original values, avoiding two separately rounded means.
    return np.array([math.fsum([*u[:,i],*(-b[:,i])])/len(u) for i in range(u.shape[1])])

def exact_coalition(utility,baseline,ix,cap):
    s=len(utility);g=[]
    for i in ix:
        g.append(sum((Fraction(float(utility[k,i]))-Fraction(float(baseline[k,i])) for k in range(s)),Fraction())/s)
    surplus=sum((min(max(x,0),Fraction(float(c)))-max(-x,0) for x,c in zip(g,cap)),Fraction())
    return np.array([float(x) for x in g]),surplus

def near_feasibility_boundary(utility,baseline,ix,surplus):
    # Deliberately conservative trigger; it is not spent as an economic tolerance.
    magnitude=math.fsum(np.abs(utility[:,ix]).ravel())+math.fsum(np.abs(baseline[:,ix]).ravel())
    radius=32*np.finfo(float).eps*magnitude/len(utility)+np.finfo(float).tiny
    return abs(surplus)<=radius
