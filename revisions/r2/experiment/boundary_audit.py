"""Independent exact-rational small-network checks and Decimal replay.
No performance inference and no universal floating-point certificate.
"""
import json,math,hashlib,itertools,time,argparse
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D,localcontext
import numpy as np
from scipy.sparse import csr_matrix
from rabita.model import Problem
from rabita.plan import case
from .run import fixture
from .compare import run_search,METHODS

def rational_clear(P,b,e):
    n=len(b)
    for mask in itertools.product((False,True),repeat=n):
        active=[i for i in range(n) if mask[i]];q=list(b)
        A=[[F(i==j)-P[j][i] for j in active]+[e[i]+sum(P[j][i]*b[j] for j in range(n) if not mask[j])] for i in active]
        try:
            for k in range(len(active)):
                pivot=next(i for i in range(k,len(active)) if A[i][k]);A[k],A[pivot]=A[pivot],A[k];x=A[k][k];A[k]=[v/x for v in A[k]]
                for i in range(len(active)):
                    if i!=k:
                        x=A[i][k];A[i]=[v-x*w for v,w in zip(A[i],A[k])]
            for i,row in zip(active,A):q[i]=row[-1]
        except StopIteration:continue
        if all(q[i]==min(b[i],e[i]+sum(P[j][i]*q[j] for j in range(n))) and q[i]>=0 for i in range(n)):return q
    raise ArithmeticError('No rational fixed point')

def exact_checks():
    rows=[]
    for scale,alpha,seed in itertools.product([1e-12,1.,1e12],[0.,.02,.8],range(8)):
        rng=np.random.default_rng(seed);a=rng.uniform(0,1,(4,4));np.fill_diagonal(a,0);a=a/a.sum(axis=1)[:,None]*alpha
        P=[[F(float(x)) for x in r] for r in a];b=[F(float(x)) for x in np.full(4,scale)];e0=[F(float(x)) for x in rng.uniform(.15,1.3,4)*scale]
        amount=min(e0[0]/4,b[1]/4);fee=amount/100;delta=[-amount,amount-fee,F(0),F(0)];e1=[x+y for x,y in zip(e0,delta)]
        p0=rational_clear(P,b,e0);p1=rational_clear(P,b,e1);w=[1-sum(row) for row in P];den=sum(b)
        gain=(sum(wi*(y-x) for wi,x,y in zip(w,p0,p1))-fee)/den
        q=[min(bi,max(F(0),pi+F((-1)**i)*bi/F(1000))) for i,(bi,pi) in enumerate(zip(b,p0))]
        def residual(e):return [min(b[i],e[i]+sum(P[j][i]*q[j] for j in range(4)))-q[i] for i in range(4)]
        r0=residual(e0);r1=residual(e1)
        bounds={'transfer':(sum(max(x,0) for x in delta)-fee)/den,'capped':(sum(min(max(x,0),bi-pi) for x,bi,pi in zip(delta,b,p0))-fee)/den,'residual':(sum(max(x,0) for x in r1)+sum(max(-x,0) for x in r0)-fee)/den}
        for name,value in bounds.items():assert gain<=value,(scale,alpha,seed,name)
        rows.append({'scale':scale,'alpha':alpha,'seed':seed,'gain':str(gain),'bound_slacks':{k:str(v-gain) for k,v in bounds.items()}})
    # Strict rejection: equality and one representable value on either side.
    guard=1e-8;thresholds=[np.nextafter(guard,-np.inf),guard,np.nextafter(guard,np.inf)]
    edge=[bool(0.<t-guard) for t in thresholds];assert edge==[False,False,True]
    return {'networks':len(rows),'bound_inequalities':3*len(rows),'rows':rows,'strict_guard_boundary':edge}

def decimal_value(p,e,fee,precision):
    with localcontext() as ctx:
        ctx.prec=precision
        b=[D(float(x)) for x in p.b];pt=p.P.T.tocsr();incoming=[[(int(pt.indices[k]),D(float(pt.data[k]))) for k in range(pt.indptr[i],pt.indptr[i+1])] for i in range(p.n)]
        row_sums=[sum(D(float(x)) for x in p.P.data[p.P.indptr[i]:p.P.indptr[i+1]]) for i in range(p.n)];w=[1-x for x in row_sums];den=sum(b);lam=D(float(p.case['distress']))
        objectives=[];utilities=[];max_error=D(0);alpha=max(row_sums);tol=den*D(10)**(-precision+20)
        for ee,ff in zip(e,fee):
            ee=[D(float(x)) for x in ee];q=b.copy()
            for it in range(3000):
                inc=[sum(v*q[j] for j,v in row) for row in incoming];z=[min(b[i],ee[i]+inc[i]) for i in range(p.n)]
                step=sum(abs(x-y) for x,y in zip(q,z));q=z
                if step<tol:break
            else:raise ArithmeticError('Decimal reference did not converge')
            inc=[sum(v*q[j] for j,v in row) for row in incoming]
            max_error=max(max_error,step/(1-alpha))
            objectives.append((sum((bi-qi)*wi for bi,qi,wi in zip(b,q,w))+D(float(ff)))/den)
            utilities.append([max(ee[i]+inc[i]-q[i],0)-lam*(b[i]-q[i]) for i in range(p.n)])
        return sum(objectives)/len(e),[sum(u[i] for u in utilities)/len(e) for i in range(p.n)],max_error

def replay():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text());runs=[]
    for noise,seed in itertools.product([0.,.15,.35],[8400000,8400001]):
        c=case(dict(cfg,train_shocks=4,test_shocks=8),'r2_boundary','US_FDIC','2025-06-30',8,seed,{'noise':noise,'degree':3},16,list(METHODS));p=Problem(fixture(),c,4,8);cache={};events=[]
        def value(e,fee,prec):
            key=(e.tobytes(),fee.tobytes(),prec)
            if key not in cache:cache[key]=decimal_value(p,e,fee,prec)
            return cache[key]
        def hook(p,groups,old,new,ub,threshold,skip):
            with localcontext() as ctx:
                ctx.prec=120
                z=np.zeros(len(p.obs_train));base80=value(p.obs_train,z,80);base=value(p.obs_train,z,120)
                a80=value(old['e'],old['fee'],80);b80=value(new['e'],new['fee'],80);a=value(old['e'],old['fee'],120);b=value(new['e'],new['fee'],120)
                agreement=max(abs(a[0]-a80[0]),abs(b[0]-b80[0]),max(abs(x-y) for x,y in zip(b[1],b80[1])),max(abs(x-y) for x,y in zip(base[1],base80[1])))
                assert agreement<D('1e-55')
                gains=[x-y for x,y in zip(b[1],base[1])];surpluses=[]
                for g in groups:
                    surpluses.append(sum(min(max(gains[i],0),D(float(p.case['comp_cap']*max(p.eq[i],0))))-max(-gains[i],0) for i in g))
                m=min(surpluses);mp_ir=m>=-D('1e-55');gain=a[0]-b[0];err=abs(D(float(old['objective']-new['objective']))-gain)
                ir_mismatch=bool(mp_ir!=bool(new['ir']));false_prune=bool(skip and mp_ir and gain>D(float(threshold))+D('1e-12'))
                row={'groups':[list(g) for g in groups],'float_ir':bool(new['ir']),'reference_ir':mp_ir,'ir_mismatch':ir_mismatch,'near_zero_reference_surplus':bool(abs(m)<D('1e-55')),'minimum_reference_surplus':str(m),'gain_error':float(err),'precision_agreement':str(agreement),'false_pruning':false_prune,'rejected':bool(skip),'computed_improvement_margin':float(old['objective']-new['objective']-1e-12),'pruning_margin':None if ub is None else float(threshold-1e-8-ub)}
                events.append(row);return row
        results=[]
        for method in METHODS:results.append(run_search(p,method,16,diagnostics=True,shadow=True,audit_callback=hook))
        runs.append({'noise':noise,'seed':seed,'events':events,'groups':{r['method']:r['groups'] for r in results},'ir_mismatches':sum(x['ir_mismatch'] for x in events),'false_pruning':sum(x['false_pruning'] for x in events),'max_gain_error':max(x['gain_error'] for x in events),'reference_policy':'80/120 decimal digits; represented inputs; residual convergence, not complete interval arithmetic'})
    return runs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    exact=exact_checks();(a.out/'EXACT_RATIONAL.json').write_text(json.dumps(exact,indent=2))
    runs=replay();(a.out/'PRECISION_REPLAY.json').write_text(json.dumps(runs,indent=2))
    summary={'exact_networks':exact['networks'],'exact_bound_checks':exact['bound_inequalities'],'replay_cases':len(runs),'replay_candidate_evaluations':sum(len(r['events']) for r in runs),'ir_mismatches':sum(r['ir_mismatches'] for r in runs),'false_pruning':sum(r['false_pruning'] for r in runs),'max_gain_error':max(r['max_gain_error'] for r in runs),'scope':'FINITE_BOUNDARY_CHECKS_NOT_GLOBAL_CERTIFICATION'}
    (a.out/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
