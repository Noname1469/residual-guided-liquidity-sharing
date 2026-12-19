"""Finite-horizon liquidity clearing with contingent, cash-conserving transfers.
The network is reconstructed. Side payments are a separate transferable-utility
settlement, not an injection into liquidity. All parameters are explicit.
"""
import itertools,math,time
import numpy as np
from scipy.sparse import csr_matrix
from .util import seed,require
from .numerics import mean_change,exact_coalition,near_feasibility_boundary,clearing_tolerance
TOL=1e-10

def rng(*a): return np.random.default_rng(seed(*a))

def sample_banks(rows,case):
    n=case['n']; r=rng('bank_sample',case['region'],case['date'],case['seed'])
    if n>len(rows): raise RuntimeError('No bank duplication permitted')
    # Nested size-stratified sampling: one balanced ordering for a fixed source/date/seed.
    a=np.asarray([x['assets'] for x in rows]); order=np.argsort(a,kind='stable'); bins=[r.permutation(b) for b in np.array_split(order,min(10,len(order)))]
    ordering=[]
    for pos in range(max(map(len,bins))):
        for b in bins:
            if pos<len(b):ordering.append(int(b[pos]))
    return [rows[i] for i in ordering[:n]]

def make_network(a,c):
    n=len(a); r=rng('network',c['region'],c['date'],c['seed'],n,c['topology']); deg=min(c['degree'],n-1)
    perm=rng('planted_groups',c['region'],c['date'],c['seed'],n).permutation(n); group=np.empty(n,dtype=int);group[perm]=np.arange(n)//max(4,min(32,int(np.sqrt(n)*2)))
    order=np.argsort(a); rank=np.empty(n,dtype=int);rank[order]=np.arange(n)
    src=[];dst=[];wt=[]
    for i in range(n):
        others=np.delete(np.arange(n),i); mode=c['topology']
        if mode=='modular': w=np.where(group[others]==group[i],20.,1.)
        elif mode=='core_periphery': w=(a[others]/np.median(a))**.45;w=np.clip(w,.05,30.)
        elif mode=='assortative': w=np.exp(-5*np.abs(rank[others]-rank[i])/max(n-1,1))+.025
        elif mode=='random': w=np.ones(n-1)
        else: raise ValueError(mode)
        js=r.choice(others,size=deg,replace=False,p=w/w.sum());ww=r.lognormal(0,.65,deg)*np.sqrt(a[js]/np.median(a));ww=ww/ww.sum()*c['interbank']
        src.extend([i]*deg);dst.extend(js.tolist());wt.extend(ww.tolist())
    P=csr_matrix((wt,(src,dst)),shape=(n,n));P.sort_indices()
    require(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel()-c['interbank']))<1e-12,'Liability allocation invalid')
    return P,group

def graph_blocks(P):
    # No access to planted communities: bounded deterministic BFS on observed graph.
    G=(P+P.T).tocsr();n=G.shape[0];deg=np.asarray(G.sum(axis=1)).ravel();lab=np.full(n,-1,dtype=int);maxsize=max(4,min(32,int(np.sqrt(n)*2)));b=0
    for s in np.argsort(-deg,kind='stable'):
        if lab[s]>=0:continue
        queue=[int(s)];lab[s]=b;head=0
        while head<len(queue) and len(queue)<maxsize:
            i=queue[head];head+=1;st,en=G.indptr[i:i+2];ix=G.indices[st:en];val=G.data[st:en]
            for j in ix[np.argsort(-val,kind='stable')]:
                if lab[j]<0:
                    lab[j]=b;queue.append(int(j))
                    if len(queue)>=maxsize:break
        b+=1
    return lab

def shocks(a,cash,c,labels,split,count):
    r=rng('shocks',c['region'],c['date'],c['seed'],len(a),split)
    n=len(a);rho=c['rho'];mix=c['severity'];
    z=np.sqrt(rho)*r.standard_normal((count,1))+np.sqrt(1-rho)*(.45*r.standard_normal((count,int(labels.max())+1))[:,labels]+np.sqrt(1-.45**2)*r.standard_normal((count,n)))
    # Positive common shocks decrease available cash and other monetizable assets.
    stress=np.clip(mix*(.65+.65*z),0,.65)
    haircut=np.clip(.15+2*stress,0,.98)
    e=np.maximum(0,cash[None,:]*c['reserve']*(1-stress)+(a-cash)[None,:]*c['mobilization']*(1-haircut)-stress*a[None,:]*.10)
    return e

def clearing(P,b,e,reference=False):
    # Greatest fixed point, with external liabilities guaranteeing contraction.
    p=np.broadcast_to(b,e.shape).copy();Pt=P.T.tocsr();dense=P.toarray() if reference else None;tol=clearing_tolerance(b)
    for it in range(200):
        inc=p@dense if reference else (Pt@p.T).T
        q=np.minimum(b,np.maximum(e+inc,0.))
        if np.max(np.sum(np.abs(q-p),axis=1))<=tol:
            p=q;break
        p=q
    else: raise RuntimeError('Clearing iteration did not converge')
    inc=p@dense if reference else (Pt@p.T).T
    require(np.max(np.sum(np.abs(p-np.minimum(b,np.maximum(e+inc,0))),axis=1))<=tol*2,'Clearing residual')
    equity=np.maximum(e+inc-p,0);unpaid=b-p
    return p,inc,equity,unpaid

class Problem:
    def __init__(self,rows,c,train,test,reference=False):
        self.case=c;self.banks=sample_banks(rows,c);a=np.array([x['assets'] for x in self.banks]);self.scale=float(a.sum());self.a=a/self.scale;self.l=np.array([x['liabilities'] for x in self.banks])/self.scale;self.cash=np.minimum(self.a,np.array([x['cash'] for x in self.banks])/self.scale);self.eq=np.array([x['equity'] for x in self.banks])/self.scale
        self.n=len(a);self.b=c['due']*self.l;self.den=float(self.b.sum());require(self.den>0,'Zero obligations')
        self.P,self.planted=make_network(self.a,c);self.blocks=graph_blocks(self.P);self.reference=reference;self.ext=1-np.asarray(self.P.sum(axis=1)).ravel()
        self.train=shocks(self.a,self.cash,c,self.planted,'train',train);self.test=shocks(self.a,self.cash,c,self.planted,'test',test)
        self.target=int(rng('target',c['region'],c['date'],c['seed'],self.n).integers(self.n)); self.obs_train=self.train.copy();self.obs_test=self.test.copy()
        if c.get('noise',0):
            for name in ('train','test'):
                x=getattr(self,'obs_'+name);rr=rng('info',name,c['region'],c['date'],c['seed'],self.n);x*=np.exp(rr.normal(-c['noise']**2/2,c['noise'],x.shape))
        self.true_train_base=self.base(self.train);self.true_test_base=self.base(self.test)
        self.trainbase=self.base(self.obs_train);self.testobsbase=self.base(self.obs_test)
    def base(self,e):
        p,inc,eq,unpaid=clearing(self.P,self.b,e,self.reference)
        return {'p':p,'incoming':inc,'u':eq-self.case['distress']*unpaid,'loss':(unpaid*self.ext).sum(axis=1)/self.den,'total_unpaid':unpaid.sum(axis=1)/self.den,'default':(unpaid>1e-10).sum(axis=1)}
    def movement(self,g,actual,report,incoming):
        ix=np.array(g,dtype=int);fee=self.case['fee'];avail=report[:,ix]+incoming[:,ix]-self.b[ix]
        donor=np.minimum(np.maximum(avail,0),self.case['transfer_cap']*actual[:,ix]/(1+fee));need=np.maximum(-avail,0)
        d=donor.sum(axis=1);s=need.sum(axis=1);t=np.minimum(d,s)
        sent=donor*np.divide(t,d,out=np.zeros_like(t),where=d>0)[:,None];got=need*np.divide(t,s,out=np.zeros_like(t),where=s>0)[:,None]
        delta=got-(1+fee)*sent;cost=fee*sent.sum(axis=1)
        require(np.max(np.abs(delta.sum(axis=1)+cost))<=1e-12,'Cash conservation violated')
        return ix,delta,cost,t
    def compensation(self,groups,utility,base):
        gains=mean_change(utility,base['u'])
        comp=np.zeros(self.n);feasible=True
        require(np.all(np.isfinite(gains)), 'Nonfinite bargaining gains')
        for g in groups:
            ix=np.array(g);gain=gains[ix];cap=self.case['comp_cap']*np.maximum(self.eq[ix],0)
            require(np.all(np.isfinite(cap)) and np.all(cap>=0), 'Invalid compensation cap')
            # Feasibility is a resource inequality, not an absolute solver tolerance.
            # A local 1e-10 tolerance cannot be spent once per coalition.
            # fsum preserves small shortfalls even in mixed-scale coalitions.
            need=np.maximum(-gain,0);available=np.minimum(np.maximum(gain,0),cap)
            surplus=math.fsum([*available, *(-need)])
            if near_feasibility_boundary(utility,base['u'],ix,surplus):
                gain,exact_surplus=exact_coalition(utility,base['u'],ix,cap)
                gains[ix]=gain
                if exact_surplus<0:
                    feasible=False;continue
                need=np.maximum(-gain,0);available=np.minimum(np.maximum(gain,0),cap)
                surplus=math.fsum([*available,*(-need)])
                # If rounded gains cannot represent a feasible settlement, reject;
                # never turn a negative exact surplus into an accepted package.
            if surplus<0:
                feasible=False;continue
            if self.case.get('settlement','nash')=='minimal':
                total=math.fsum(need);supply=math.fsum(available)
                payment=need-available*(total/supply) if total>0 and supply>0 else np.zeros(len(ix))
            else:
                # Lower utility bounds incorporate IR and the donor cap. The
                # slack is exactly the surplus above (up to arithmetic roundoff).
                # Fill the lowest utility levels first, with no economic tolerance
                # in the active-set decisions. This is the symmetric Nash solution.
                lower=np.maximum(gain-cap,0);ls=np.sort(lower);m=len(ls)
                level=ls[0];remaining=surplus
                for k in range(1,m):
                    cost=k*(ls[k]-level)
                    if remaining<=cost:
                        level+=remaining/k;remaining=0.;break
                    remaining-=cost;level=ls[k]
                else:
                    level+=remaining/m
                target=np.maximum(lower,level);payment=target-gain
            # Correct only arithmetic roundoff (relative to this coalition's
            # gain/payment scale), never an economic shortfall. In particular,
            # an infeasible candidate cannot generate a net positive payment.
            scale=max(math.fsum(np.abs(gain)),math.fsum(np.abs(payment)),np.finfo(float).tiny)
            rt=64*np.finfo(float).eps*scale
            residual=math.fsum(payment)
            require(abs(residual)<=rt, 'Coalition settlement residual exceeds floating-point roundoff')
            if residual>0:
                headroom=np.minimum(gain+payment,cap+payment)
                j=int(np.argmax(headroom))
                require(headroom[j]+rt>=residual,'Insufficient roundoff correction headroom')
                payment[j]-=residual
            elif residual<0:
                j=int(np.argmax(np.abs(payment)));payment[j]-=residual
            require(abs(math.fsum(payment))<=rt, 'Coalition budget imbalance')
            require(np.all(payment>=-cap-rt) and np.all(gain+payment>=-rt), 'Bargaining constraint violated')
            comp[ix]=payment
        require(abs(math.fsum(comp))<=TOL and abs(comp.sum())<=TOL,'Non-budget-balanced compensation')
        return feasible,comp,gains
    def evaluate(self,groups,actual,report,obsbase,truebase,comp=None,record=False):
        e=actual.copy();fee=np.zeros(len(e));moved=np.zeros(len(e));seen=set()
        for g in groups:
            require(len(g)>=2 and len(g)<=self.case['cap'] and not (seen&set(g)),'Invalid partition');seen.update(g)
            ix,delta,cost,t=self.movement(g,actual,report,obsbase['incoming']);e[:,ix]+=delta;fee+=cost;moved+=t
        require(np.min(e)>=-1e-12,'Negative post-transfer liquidity');e=np.maximum(e,0)
        p,inc,eq,unpaid=clearing(self.P,self.b,e,self.reference);u=eq-self.case['distress']*unpaid;loss=(unpaid*self.ext).sum(axis=1)/self.den;objective=loss+fee/self.den
        if comp is None: feasible,comp,gains=self.compensation(groups,u,truebase)
        else: feasible=True;gains=mean_change(u,truebase['u'])
        ids=np.array(sorted(seen),dtype=int);net=gains+comp
        out={'objective':float(objective.mean()),'ir':bool(feasible),'comp':comp,'mean_loss':float(loss.mean())}
        if record:
            out.update(loss_vector=loss.tolist(),objective_vector=objective.tolist(),total_unpaid=float(unpaid.sum(axis=1).mean()/self.den),cvar95=float(np.sort(loss)[-max(1,math.ceil(.05*len(loss))):].mean()),fee=float(fee.mean()/self.den),transfer=float(moved.mean()/self.den),defaults=float((unpaid>1e-10).sum(axis=1).mean()),member_ir_fraction=float(np.mean(net[ids]<-TOL)) if len(ids) else 0.,all_ir_fraction=float(np.mean(net<-TOL)),member_min_gain=float(net[ids].min()/self.den) if len(ids) else 0.,mean_utility=(u.mean(axis=0)+comp).tolist(),baseline_utility=truebase['u'].mean(axis=0).tolist(),target_gain=float(net[self.target]/self.den),comp_l1=float(np.abs(comp).sum()/self.den))
        return out
    def train_eval(self,g): return self.evaluate(g,self.obs_train,self.obs_train,self.trainbase,self.trainbase)
    def finish(self,g,comp,record=True): return self.evaluate(g,self.test,self.obs_test,self.testobsbase,self.true_test_base,comp,record)
    def bound(self):
        # External unpaid >= max(external dues - total external assets, 0), scenario by scenario.
        return float(np.maximum(float((self.b*self.ext).sum())-self.test.sum(axis=1),0).mean()/self.den)
    def proxy(self):
        avail=self.obs_train+self.trainbase['incoming']-self.b
        return np.maximum(avail,0).mean(axis=0),np.maximum(-avail,0).mean(axis=0)

def candidates(p,method,budget):
    n=p.n;cap=min(p.case['cap'],n);k=min(p.case['neighbors'],n-1);r=rng('candidates',p.case['region'],p.case['date'],p.case['n'],p.case['seed'],method);sur,defi=p.proxy();P=(p.P+p.P.T).tocsr();
    def score(i,j):return min(sur[i],defi[j])+min(sur[j],defi[i])
    def pair_score(g):return score(*g)
    maxcand=max(100,budget*5);pool=[];seen=set()
    def add(g,tier=0):
        g=tuple(sorted(set(map(int,g))))
        if 2<=len(g)<=cap and g not in seen:seen.add(g);pool.append((g,tier))
    # Precompute graph neighbours ordered by complementarity, ties deterministic.
    local=[]
    for i in range(n):
        s,e=P.indptr[i:i+2];js=P.indices[s:e].tolist();local.append(sorted(js,key=lambda j:(-score(i,j),j)))
    if method in ('dense','dense_relaxed'):
        # Unrestricted global pair proposal universe. Cap applies to evaluations, not proposal ranking.
        ii,jj=np.triu_indices(n,1);sc=np.minimum(sur[ii],defi[jj])+np.minimum(sur[jj],defi[ii]);order=np.lexsort((jj,ii,-sc));top=[(int(ii[x]),int(jj[x])) for x in order[:maxcand]]
        pairs=top
    elif method=='random':
        if n<=30:
            pairs=list(itertools.combinations(range(n),2));r.shuffle(pairs)
        else:
            pairs=[tuple(r.choice(n,2,replace=False)) for _ in range(maxcand)]
    elif method=='static_sparse':
        pairs=sorted({tuple(sorted((i,j))) for i in range(n) for j in local[i][:k]},key=lambda g:(-pair_score(g),g))
    elif method in ('adaptive','adaptive_local','adaptive_no_expand'):
        # Fixed, non-oracular staged expansion: observed graph blocks, wider adjacency,
        # then bridges and globally complementary pairs, interleaved by tier.
        loc=sorted({tuple(sorted((i,j))) for i in range(n) for j in local[i][:k] if method!='adaptive_local' or p.blocks[i]==p.blocks[j]},key=lambda g:(-pair_score(g),g))
        block=[];bridge=[];wide=[];glob=[]
        best_s=np.argsort(-sur,kind='stable');best_d=np.argsort(-defi,kind='stable')
        for i in range(n):
            ids=np.flatnonzero(p.blocks==p.blocks[i]); ids=ids[ids!=i]; ids=sorted(ids,key=lambda j:(-score(i,j),j))[:max(2,k)]
            block += [tuple(sorted((i,int(j)))) for j in ids]
            if method!='adaptive_no_expand':wide += [tuple(sorted((i,j))) for j in local[i][k:min(len(local[i]),max(8,4*k))] if method!='adaptive_local' or p.blocks[i]==p.blocks[j]]
            if method=='adaptive':
                bridge += [tuple(sorted((i,j))) for j in local[i] if p.blocks[j]!=p.blocks[i]][:max(2,k)]
                ids=np.unique(np.r_[best_s[:max(8,k)],best_d[:max(8,k)]]);js=sorted((int(j) for j in ids if j!=i and p.blocks[j]!=p.blocks[i]),key=lambda j:(-score(i,j),j))[:max(2,k)]
                glob += [tuple(sorted((i,j))) for j in js]
        tiers=[(i,sorted(set(t),key=lambda g:(-pair_score(g),g))) for i,t in enumerate([loc,block,wide,bridge,glob]) if t]
        pairs=[];width=max(1,budget//max(1,len(tiers)*4))
        # Interleave blocks so bridges get evaluations even if local candidate lists are huge.
        for start in range(0,max((len(t) for _,t in tiers),default=0),width):
            for tier,t in tiers:pairs+=[(i,j,tier) for i,j in t[start:start+width]]
            if len(pairs)>=maxcand*2:break
    else: raise ValueError(method)
    # Interleave pair and larger coalition proposals; no method is allowed bigger coalitions.
    global_order=np.unique(np.r_[np.argsort(-sur)[:max(8,cap*2)],np.argsort(-defi)[:max(8,cap*2)]])
    for pair in pairs:
        i,j=pair[:2];tier=pair[2] if len(pair)==3 else 0
        if i==j:continue
        add((i,j),tier)
        if cap>2:
            if method=='random':extra=r.permutation(n).tolist()
            elif method in ('static_sparse','adaptive_no_expand','adaptive_local'):
                extra=list(dict.fromkeys(local[i]+local[j]));extra=[x for x in extra if (method!='static_sparse' or x in local[i][:k] or x in local[j][:k])]
                if method=='adaptive_local':extra=[x for x in extra if p.blocks[x] in (p.blocks[i],p.blocks[j])]
                if method=='adaptive_no_expand':extra=[x for x in extra if x in local[i][:k] or x in local[j][:k]]
                extra=sorted(extra,key=lambda x:(-max(score(i,x),score(j,x)),x))
            else:extra=sorted(set(local[i]+local[j]+global_order.tolist()),key=lambda x:(-max(score(i,x),score(j,x)),x))
            g=[i,j]
            for x in extra:
                if x not in g:g.append(int(x));add(g,tier)
                if len(g)>=cap:break
        if len(pool)>=maxcand:break
    return pool[:maxcand]

def search(p,method,budget):
    t0=time.process_time();w0=time.perf_counter();base=p.train_eval([]);current=base;groups=[];used=set();calls=0;rejected=0;improving=0;overlap=0;trace=[]
    if method=='no_pool':pool=[]
    else:pool=candidates(p,method,budget)
    # Best improvement within fixed-size batches, with cumulative partition re-evaluation.
    batchsize=max(4,min(32,budget//8));pending=[]
    from collections import deque,Counter
    queues={t:deque(g for g,k in pool if k==t) for t in sorted(set(k for _,k in pool))}
    active=1;tiers_used=Counter();last_expansion=-1
    while calls<budget and any(queues.values()):
        live=[t for t,q in queues.items() if q]
        if method=='adaptive':
            allowed=[t for t in live if t<=active]
            # Reserve every fourth evaluated proposal for a wide/bridge/global tier
            # after an initial local batch; otherwise expand upon stagnation.
            exploratory=[t for t in live if t>=2]
            if calls>=batchsize and calls%4==3 and exploratory:
                tier=exploratory[(calls//4)%len(exploratory)]
            elif allowed:tier=allowed[calls%len(allowed)]
            else:tier=min(live);active=max(active,tier)
        else:
            # Preserve authored interleaving for nonadaptive methods via one global queue.
            if last_expansion==-1:
                queues={0:deque(g for g,_ in pool)};last_expansion=0
            tier=0
        g=queues[tier].popleft()
        if used.intersection(g):overlap+=1;continue
        v=p.train_eval(groups+[g]);calls+=1;tiers_used[tier]+=1
        admissible=(method=='dense_relaxed' or v['ir'])
        if not admissible:rejected+=1
        if admissible and v['objective']<current['objective']-1e-12:
            pending.append((v['objective'],g,v));improving+=1
        if calls%batchsize==0 or calls==budget:
            if pending:
                _,best,current=min(pending,key=lambda x:(x[0],x[1]));groups.append(best);used.update(best);trace.append([calls,list(best),current['objective']])
            elif method=='adaptive':active=min(4,active+1)
            pending=[]
    if pending:
        _,best,current=min(pending,key=lambda x:(x[0],x[1]));groups.append(best);used.update(best);trace.append([calls,list(best),current['objective']])
    # Unconstrained benchmark has no side-payments and cannot claim individual rationality.
    comp=current['comp'] if method!='dense_relaxed' else np.zeros(p.n)
    held=p.finish(groups,comp);held.pop('comp');held.pop('ir');held.update(method=method,groups=[list(g) for g in groups],comp=comp.tolist(),search_calls=calls,candidate_count=len(pool),tier_calls=dict(tiers_used),overlap_skips=overlap,ir_rejections=rejected,improving_candidates=improving,train_objective=current['objective'],train_ir=bool(current['ir']),trace=trace,member_count=len(used),accepted_groups=len(groups),cpu_seconds=time.process_time()-t0,wall_seconds=time.perf_counter()-w0)
    return held

def partitions(items,cap):
    if not items:yield [];return
    x=items[0];rest=items[1:]
    for size in range(0,min(cap-1,len(rest))+1):
        for subset in itertools.combinations(rest,size):
            chosen=set(subset);remaining=tuple(y for y in rest if y not in chosen)
            for tail in partitions(remaining,cap):yield ([(x,)+subset] if size else [])+tail

def oracle(p):
    start=time.process_time();best_ir=None;best_rel=None;num=0;feasible=0
    for groups in partitions(tuple(range(p.n)),p.case['cap']):
        v=p.train_eval(groups);num+=1
        entry=(v['objective'],tuple(groups),v)
        if best_rel is None or entry[:2]<best_rel[:2]:best_rel=entry
        if v['ir']:
            feasible+=1
            if best_ir is None or entry[:2]<best_ir[:2]:best_ir=entry
    out=[]
    for name,e in [('exact_relaxed',best_rel),('exact_ir',best_ir)]:
        val,g,v=e;comp=v['comp'] if name=='exact_ir' else np.zeros(p.n);h=p.finish(g,comp);h.pop('comp');h.pop('ir');h.update(method=name,groups=[list(x) for x in g],comp=comp.tolist(),train_objective=val,train_ir=v['ir'],search_calls=num,accepted_groups=len(g),member_count=sum(map(len,g)),cpu_seconds=time.process_time()-start,wall_seconds=0.,partitions=num,feasible_partitions=feasible);out.append(h)
    return out

def solve(rows,c,reference=False):
    p=Problem(rows,c,c['train'],c['test'],reference=reference);methods=c['methods'];results=[search(p,m,c['budget']) for m in methods]
    if c['branch']=='oracle':results+=oracle(p)
    # Separate strategic experiment: rerun mechanism under one preselected bank misreport.
    if c['branch']=='strategic':
        honest=next(x for x in results if x['method']=='adaptive');honest_pay=honest['mean_utility'][p.target];strategic=[]
        for mis in (-.5,-.2,.2,.5):
            p2=Problem(rows,c,c['train'],c['test'],reference=reference);p2.obs_train[:,p2.target]*=1+mis;p2.obs_test[:,p2.target]*=1+mis;p2.trainbase=p2.base(p2.obs_train);p2.testobsbase=p2.base(p2.obs_test)
            x=search(p2,'adaptive',c['budget']);x['method']=f'adaptive_misreport_{mis:+.1f}';x['manipulation_gain_bp']=(x['mean_utility'][p2.target]-honest_pay)/p2.den*1e4;strategic.append(x)
        results+=strategic
    base=next(x for x in results if x['method']=='no_pool');bound=p.bound()
    for x in results:
        require(x['objective']>=bound-1e-9,'Proven lower bound violation');x['gain_bp']=(base['objective']-x['objective'])*1e4;x['loss_gain_bp']=(base['mean_loss']-x['mean_loss'])*1e4;x['train_gain_bp']=(base['train_objective']-x['train_objective'])*1e4
        require(x['search_calls']<=c['budget'] or x['method'].startswith('exact'),'Budget violated')
    out=dict(case=c,bank_ids=[x['bank'] for x in p.banks],target_bank=p.banks[p.target]['bank'],scale=p.scale,external_unpaid_lower_bound=bound,graph={'edges':int(p.P.nnz),'blocks':int(p.blocks.max())+1,'within_planted':float(np.mean(p.planted[p.P.nonzero()[0]]==p.planted[p.P.nonzero()[1]])),'within_detected':float(np.mean(p.blocks[p.P.nonzero()[0]]==p.blocks[p.P.nonzero()[1]]))},results=results)
    if c['branch']=='oracle':
        o={x['method']:x for x in results};require(o['exact_relaxed']['train_objective']<=o['exact_ir']['train_objective']+1e-10,'Oracle ordering');require(all(o['exact_ir']['train_objective']<=x['train_objective']+1e-10 for x in results if not x['method'].endswith('relaxed')),'Heuristic beats exact IR oracle')
    return out
