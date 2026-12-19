"""Four matched screening variants. New evidence only; frozen v6 is imported unchanged.

Directed lower iteration encloses the exact clearing of the represented inputs
under IEEE-754 binary64, gradual underflow and correctly rounded basic operations.
It is not a certificate for the complete floating-point search decision.
"""
import math,time,hashlib,json
from collections import Counter,defaultdict
import numpy as np
from rabita.model import candidates,TOL
from rabita.v6model import evaluate,GUARD
from rabita.numerics import mean_change,clearing_tolerance

METHODS=('warm','transfer','capped','residual')

def lower_clearing(p,e,steps=8):
    """Monotone directed lower enclosure, starting at zero; no convergence claim.

    Every nonnegative product and addition is rounded one representable step down.
    min(b,e+incoming) is nondecreasing. By induction the result is <= p*(e).
    Cost belongs to the capped method, including after each commitment.
    """
    if not np.all(np.isfinite(e)) or np.any(e<0):raise ValueError('Invalid resources')
    pt=p.P.T.tocsr();z=np.zeros_like(e)
    for _ in range(steps):
        inc=np.zeros_like(e)
        for i in range(p.n):
            a=np.zeros(len(e))
            for k in range(pt.indptr[i],pt.indptr[i+1]):
                prod=np.maximum(0,np.nextafter(pt.data[k]*z[:,pt.indices[k]],-np.inf))
                a=np.maximum(0,np.nextafter(a+prod,-np.inf))
            inc[:,i]=a
        z=np.minimum(p.b,np.maximum(0,np.nextafter(e+inc,-np.inf)))
    return z

def residual_parts(p,v):
    r=np.minimum(p.b,np.maximum(v['e']+v['inc'],0))-v['p']
    return r,np.maximum(r,0).sum(axis=1),np.maximum(-r,0).sum(axis=1)

def interval_diagnostic(p,old,new):
    _,op,on=residual_parts(p,old);_,np_,nn=residual_parts(p,new)
    # Exact-real residual interpretation; sparse matvec/roundoff not enclosed.
    return {'overstatement_bound_before_roundoff':float((nn+op).mean()/p.den),
            'understatement_bound_before_roundoff':float((np_+on).mean()/p.den)}

def run_search(p,method,budget,lower_steps=8,diagnostics=False,shadow=False,audit_callback=None):
    if method not in METHODS:raise ValueError(method)
    start=time.process_time();wall=time.perf_counter();stage=defaultdict(float);pt=p.P.T.tocsr()
    iterations=Counter()
    def timed_evaluate(gs,e,fee,q,category):
        t=time.process_time();z=q.copy();tol=clearing_tolerance(p.b)
        for it in range(200):
            inc=(pt@z.T).T;nxt=np.minimum(p.b,np.maximum(e+inc,0.))
            done=np.max(np.sum(np.abs(nxt-z),axis=1))<=tol;z=nxt
            if done:break
        else:raise RuntimeError('warm clearing failed')
        inc=(pt@z.T).T
        if np.max(np.sum(np.abs(z-np.minimum(p.b,np.maximum(e+inc,0.))),axis=1))>2*tol:raise RuntimeError('residual check')
        iterations[category]+=it+1;stage[category+'_clearing']+=time.process_time()-t
        t=time.process_time();unpaid=p.b-z;u=np.maximum(e+inc-z,0)-p.case['distress']*unpaid
        ir,comp,_=p.compensation(gs,u,p.trainbase);obj=float(((unpaid*p.ext).sum(axis=1)+fee).mean()/p.den)
        stage[category+'_settlement_objective']+=time.process_time()-t
        return dict(p=z,inc=inc,e=e,fee=fee,objective=obj,comp=comp,ir=ir)
    t=time.process_time();cur=timed_evaluate([],p.obs_train.copy(),np.zeros(len(p.obs_train)),p.trainbase['p'],'initial');stage['initial_evaluation']=time.process_time()-t
    t=time.process_time();pool=candidates(p,'dense',budget);stage['proposal_generation']=time.process_time()-t
    pool_digest=hashlib.sha256(json.dumps(pool,default=lambda v:int(v)).encode()).hexdigest()
    groups=[];used=set();attempts=calls=pruned=pending=0;best=None;batch=max(4,min(32,budget//8));trace=[];events=[];counts=Counter();failures=[]
    def prepare():
        t=time.process_time()
        state=lower_clearing(p,cur['e'],lower_steps) if method=='capped' else residual_parts(p,cur) if method=='residual' else None
        stage['bound_state']=stage.get('bound_state',0)+time.process_time()-t
        return state
    state=prepare()
    for g,tier in pool:
        if attempts>=budget:break
        if used.intersection(g):continue
        attempts+=1;pending+=1;phase='initial' if not groups else 'later';counts[phase+'_attempts']+=1
        t=time.process_time();ix,delta,cost,moved=p.movement(g,p.obs_train,p.obs_train,p.trainbase['incoming']);ee=cur['e'][:,ix]+delta
        if ee.min()<-1e-12:raise ValueError('Negative candidate resources')
        ee=np.maximum(ee,0);stage['movement']=stage.get('movement',0)+time.process_time()-t
        threshold=cur['objective']-(best[0] if best else cur['objective']);ub=None;skip=False
        t=time.process_time()
        if method=='transfer':ub=float((moved-cost).mean()/p.den)
        elif method=='capped':
            cap=np.maximum(0,np.nextafter(p.b[ix]-state[:,ix],np.inf))
            ub=float((np.minimum(np.maximum(delta,0),cap).sum(axis=1)-cost).mean()/p.den)
        elif method=='residual':
            r,pos,neg=state;nr=np.minimum(p.b[ix],ee+cur['inc'][:,ix])-cur['p'][:,ix]
            ub=float((pos-np.maximum(r[:,ix],0).sum(axis=1)+np.maximum(nr,0).sum(axis=1)+neg-cost).mean()/p.den)
        if ub is not None:skip=bool(np.isfinite(ub) and ub<threshold-GUARD)
        stage['bound_update']=stage.get('bound_update',0)+time.process_time()-t
        event={'attempt':attempts,'group':list(g),'phase':phase,'bound':ub,'threshold':threshold,'rejected':skip,'pruning_margin':None if ub is None else threshold-GUARD-ub}
        if skip:pruned+=1;counts[phase+'_pruned']+=1
        if not skip or shadow:
            t=time.process_time();e=cur['e'].copy();e[:,ix]=ee
            v=timed_evaluate(groups+[g],e,cur['fee']+cost,cur['p'],'shadow' if skip else 'candidate')
            stage['shadow' if skip else 'candidate_evaluation']=stage.get('shadow' if skip else 'candidate_evaluation',0)+time.process_time()-t
            if not skip:calls+=1
            better=v['ir'] and v['objective']<cur['objective']-1e-12 and (best is None or (v['objective'],g)<best[:2])
            if skip and better:failures.append({'kind':'false_pruning','attempt':attempts})
            if diagnostics:
                if ub is not None:
                    event['bound_violation_before_guard']=cur['objective']-v['objective']-ub
                    if event['bound_violation_before_guard']>GUARD:failures.append({'kind':'bound_violation','attempt':attempts})
                _,old_pos,old_neg=residual_parts(p,cur)
                event.update(normalizer=float(p.den),incumbent_positive_residual_mean=float(old_pos.mean()),incumbent_negative_residual_mean=float(old_neg.mean()))
                event.update(interval_diagnostic(p,cur,v));event.update(candidate_ir=bool(v['ir']),computed_gain=cur['objective']-v['objective'])
                # Whole-package member post-settlement slacks in predicted training utility.
                u=np.maximum(v['e']+v['inc']-v['p'],0)-p.case['distress']*(p.b-v['p']);gain=mean_change(u,p.trainbase['u'])
                ids=np.array(sorted(used|set(g)));event['min_member_slack']=float((gain+v['comp'])[ids].min())
                if audit_callback is not None:event['precision_audit']=audit_callback(p,groups+[g],cur,v,ub,threshold,skip)
            if not skip and better:best=(v['objective'],g,v)
        if diagnostics:events.append(event)
        if pending==batch or attempts==budget:
            if best:
                _,g,cur=best;groups.append(g);used.update(g);trace.append([attempts,list(g),cur['objective']]);state=prepare()
            best=None;pending=0
    if best:
        _,g,cur=best;groups.append(g);used.update(g);trace.append([attempts,list(g),cur['objective']])
    cpu=time.process_time()-start;elapsed=time.perf_counter()-wall
    assert attempts==calls+pruned and cur['ir']
    # Postsearch validation and heldout evaluation are excluded from search timing.
    checked=evaluate(p,groups,cur['e'],cur['fee'],cur['p'],pt,False)
    if not checked['ir']:failures.append({'kind':'final_package_infeasible'})
    held=p.finish(groups,cur['comp'])
    return {'method':method,'groups':[list(g) for g in groups],'comp':cur['comp'].tolist(),'trace':trace,'train_objective':cur['objective'],'heldout_objective':held['objective'],'search_cpu':cpu,'search_wall':elapsed,'stage_cpu':dict(stage),'clearing_iterations':dict(iterations),'attempts':attempts,'cleared':calls,'pruned':pruned,'counts':dict(counts),'pool_sha256':pool_digest,'diagnostic_run':diagnostics,'shadow':shadow,'events':events,'correctness_failures':failures,'lower_steps':lower_steps if method=='capped' else None}
