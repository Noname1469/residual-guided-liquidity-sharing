"""Residual-guided search on the exact v5 movement policy.
Guarded floating-point pruning, with shadow verification; not machine interval certification.
"""
import copy,math,time,itertools
from collections import Counter
import numpy as np
from .model import Problem,candidates,search as legacy_search,oracle,TOL,rng
from .util import require,seed
from .numerics import clearing_tolerance

GUARD=1e-8

def warm_clear(p,e,q,pt):
    z=q.copy();tol=clearing_tolerance(p.b)
    for _ in range(200):
        inc=(pt@z.T).T
        nxt=np.minimum(p.b,np.maximum(e+inc,0.))
        if np.max(np.sum(np.abs(nxt-z),axis=1))<=tol:
            z=nxt;break
        z=nxt
    else:raise RuntimeError('warm clearing failed to converge')
    inc=(pt@z.T).T
    require(np.max(np.sum(np.abs(z-np.minimum(p.b,np.maximum(e+inc,0.))),axis=1))<=2*tol,'warm clearing residual')
    return z,inc

def evaluate(p,groups,e,fee,q,pt,robust):
    pay,inc=warm_clear(p,e,q,pt);unpaid=p.b-pay;u=np.maximum(e+inc-pay,0)-p.case['distress']*unpaid
    if robust:
        gains=u-p.trainbase['u'];d=np.min(np.stack([g.mean(axis=0) for g in np.array_split(gains,min(8,len(gains))) if len(g)]),axis=0)
        ir,comp,_=p.compensation(groups,d[None,:],{'u':np.zeros((1,p.n))})
    else:ir,comp,_=p.compensation(groups,u,p.trainbase)
    obj=float(((unpaid*p.ext).sum(axis=1)+fee).mean()/p.den)
    return dict(p=pay,inc=inc,e=e,fee=fee,objective=obj,comp=comp,ir=ir)

def search_new(p,method,budget,shadow=False,finalize=True):
    t0=time.process_time();w0=time.perf_counter();robust=method.endswith('_robust');base_method=method.removesuffix('_robust');prune=base_method in ('dense_bound','adaptive_bound');ptype='adaptive' if base_method=='adaptive_bound' else 'dense';pt=p.P.T.tocsr();e=p.obs_train.copy();fee=np.zeros(len(e));cur=evaluate(p,[],e,fee,p.trainbase['p'],pt,robust)
    groups=[];used=set();trace=[];pool=candidates(p,ptype,budget);calls=0;attempts=0;pruned=0;shadow_calls=0;rejected=0;overlap=0;wins=0;max_bound_violation=0.;tiers=Counter();batch=max(4,min(32,budget//8));pending=0;best=None
    def residual():
        q=cur['p'];inc=cur['inc'];r=np.minimum(p.b,np.maximum(cur['e']+inc,0))-q
        return r,np.maximum(r,0).sum(axis=1),np.maximum(-r,0).sum(axis=1)
    if prune:r0,pos,neg=residual()
    for g,tier in pool:
        if attempts>=budget:break
        if used.intersection(g):overlap+=1;continue
        attempts+=1;pending+=1;tiers[tier]+=1
        ix,delta,cost,_=p.movement(g,p.obs_train,p.obs_train,p.trainbase['incoming'])
        candidate_e=cur['e'][:,ix]+delta;require(np.min(candidate_e)>=-1e-12,'negative candidate liquidity');candidate_e=np.maximum(candidate_e,0.)
        skip=False;ub=None
        if prune:
            nr=np.minimum(p.b[ix],candidate_e+cur['inc'][:,ix])-cur['p'][:,ix]
            # Correct for the incumbent residual. Previous groups are disjoint and their policies fixed.
            ub=float((pos-np.maximum(r0[:,ix],0).sum(axis=1)+np.maximum(nr,0).sum(axis=1)+neg-cost).mean()/p.den)
            threshold=cur['objective']-(best[0] if best is not None else cur['objective'])
            skip=np.isfinite(ub) and ub<threshold-GUARD
        if skip:pruned+=1
        if not skip or shadow:
            ee=cur['e'].copy();ee[:,ix]=candidate_e
            v=evaluate(p,groups+[g],ee,cur['fee']+cost,cur['p'],pt,robust)
            if prune:
                actual=cur['objective']-v['objective'];max_bound_violation=max(max_bound_violation,actual-ub)
                require(actual<=ub+GUARD,'Residual upper bound violation')
            if skip:
                shadow_calls+=1;require(not(v['ir'] and v['objective']<cur['objective']-1e-12 and (best is None or (v['objective'],g)<best[:2])),'False pruning')
            else:
                calls+=1
                if not v['ir']:rejected+=1
                if v['ir'] and v['objective']<cur['objective']-1e-12:
                    wins+=1;entry=(v['objective'],g,v)
                    if best is None or entry[:2]<best[:2]:best=entry
        if pending==batch or attempts==budget:
            if best is not None:
                _,g,cur=best;groups.append(g);used.update(g);trace.append([attempts,list(g),cur['objective']])
                if prune:r0,pos,neg=residual()
            best=None;pending=0
    if best is not None:
        _,g,cur=best;groups.append(g);used.update(g);trace.append([attempts,list(g),cur['objective']])
    comp=cur['comp'];require(attempts==calls+pruned,'candidate accounting');require(attempts<=budget,'budget exceeded')
    if not finalize:return groups,comp,cur['objective']
    held=p.finish(groups,comp);held.pop('comp');held.pop('ir');held.update(method=method,groups=[list(g) for g in groups],comp=comp.tolist(),search_calls=calls,candidate_attempts=attempts,pruned_candidates=pruned,shadow_calls=shadow_calls,max_bound_violation=max_bound_violation,candidate_count=len(pool),tier_calls=dict(tiers),overlap_skips=overlap,ir_rejections=rejected,improving_candidates=wins,train_objective=cur['objective'],train_ir=bool(cur['ir']),trace=trace,member_count=len(used),accepted_groups=len(groups),cpu_seconds=time.process_time()-t0,wall_seconds=time.perf_counter()-w0)
    return held

def altered(p,target,mis):
    q=copy.copy(p);q.target=target;q.obs_train=p.obs_train.copy();q.obs_test=p.obs_test.copy();q.obs_train[:,target]*=1+mis;q.obs_test[:,target]*=1+mis;q.trainbase=q.base(q.obs_train);q.testobsbase=q.base(q.obs_test);return q

def strategic(p,method,budget):
    # Fix target banks ex ante. Pick best deviation exclusively on true training utility;
    # estimate its realized gain on independent test shocks. Includes truthful report.
    targets=sorted(set([p.target,int(np.argmax(p.a))]));outs=[]
    for i in targets:
        truth=altered(p,i,0.);g,t,_=search_new(truth,method,budget,finalize=False)
        tr=truth.evaluate(g,truth.train,truth.obs_train,truth.trainbase,truth.true_train_base,t,True)['mean_utility'][i];te=truth.finish(g,t)['mean_utility'][i]
        best=(0.,0.,g,t,truth);grid=[]
        for k in range(-10,11):
            mis=k*.05
            if k==0:grid.append([0.,0.]);continue
            q=altered(p,i,mis);gg,tt,_=search_new(q,method,budget,finalize=False)
            u=q.evaluate(gg,q.train,q.obs_train,q.trainbase,q.true_train_base,tt,True)['mean_utility'][i];diff=(u-tr)/p.a[i]*1e4;grid.append([mis,float(diff)])
            if diff>best[0]:best=(float(diff),mis,gg,tt,q)
        diff,mis,gg,tt,q=best;u=q.finish(gg,tt)['mean_utility'][i];outs.append({'target':int(i),'bank':p.banks[i]['bank'],'method':method,'selected_misreport':mis,'train_gain_asset_bp':diff,'heldout_gain_asset_bp':float((u-te)/p.a[i]*1e4),'heldout_gain_system_bp':float((u-te)/p.den*1e4),'grid_train_gain_asset_bp':grid})
    return outs

def solve(rows,c,reference=False):
    p=Problem(rows,c,c['train'],c['test'],reference=reference);res=[]
    for m in sorted(c['methods'],key=lambda x:seed('v6_method_order',c['id'],x)):
        if m in ('dense_warm','dense_bound','adaptive_bound','dense_bound_robust','adaptive_bound_robust'):
            x=search_new(p,m,c['budget'],shadow=c.get('shadow',False))
        else:x=legacy_search(p,m,c['budget'])
        res.append(x)
    if c['branch']=='oracle':res+=oracle(p)
    by={x['method']:x for x in res};base=by['no_pool']
    if 'dense_bound' in by and 'dense_warm' in by:
        a,b=by['dense_bound'],by['dense_warm'];require(a['groups']==b['groups'] and abs(a['train_objective']-b['train_objective'])<=1e-10,'Bound search differs from exact same-universe warm search')
        require(np.max(np.abs(np.asarray(a['comp'])-np.asarray(b['comp'])))<=1e-8,'Bound compensation mismatch')
    st=[]
    if c['branch']=='mechanism':
        for m in ['dense_bound','dense_bound_robust']:st+=strategic(p,m,c['budget'])
    for x in res:
        require(x['objective']>=p.bound()-1e-9,'Physical lower bound violated');x['gain_bp']=(base['objective']-x['objective'])*1e4;x['loss_gain_bp']=(base['mean_loss']-x['mean_loss'])*1e4;x['train_gain_bp']=(base['train_objective']-x['train_objective'])*1e4
        require(x['search_calls']<=c['budget'] or x['method'].startswith('exact'),'Call cap violation')
        if not x['method'].endswith('relaxed'):require(x['train_ir'],'Non-IR selected solution')
        require(abs(math.fsum(x['comp']))<=TOL,'Settlement imbalance')
    if c['branch']=='oracle':
        a=by['exact_relaxed'];b=by['exact_ir'];require(a['train_objective']<=b['train_objective']+1e-10,'Oracle ordering')
        for x in res:
            if not x['method'].endswith(('relaxed','robust')):require(b['train_objective']<=x['train_objective']+1e-8,'Heuristic beats exact IR oracle')
    return {'case':c,'bank_ids':[b['bank'] for b in p.banks],'results':res,'strategy':st,'external_unpaid_lower_bound':p.bound(),'scale':p.scale,'graph':{'edges':int(p.P.nnz)}}
