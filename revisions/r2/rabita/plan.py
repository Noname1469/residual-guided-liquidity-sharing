"""Frozen, outcome-independent design; no pruning based on pilot effects."""
from collections import Counter,defaultdict
from .util import seed,require
METHODS=['no_pool','random','static_sparse','dense','adaptive','dense_relaxed']
BASE={'topology':'modular','degree':8,'interbank':.12,'due':.14,'reserve':.7,'mobilization':.045,'severity':.08,'rho':.25,'fee':.002,'distress':2.,'comp_cap':.25,'transfer_cap':.6,'neighbors':2,'cap':4,'noise':0.,'settlement':'nash'}
# Distinct future test seeds; pilot and micro not inferential.

def group_rows(rows):
    g=defaultdict(list)
    for r in rows:g[(r['region'],r['date'])].append(r)
    return {k:sorted(v,key=lambda x:x['bank']) for k,v in g.items()}
def case(cfg,branch,r,d,n,s,params=None,budget=None,methods=None):
    p=BASE.copy();p.update(params or {});p.update(region=r,date=d,n=n,seed=s,branch=branch,train=cfg['oracle_train_shocks'] if branch=='oracle' else cfg['train_shocks'],test=cfg['oracle_test_shocks'] if branch=='oracle' else cfg['test_shocks'],budget=min(cfg['hard_call_cap'],budget if budget is not None else max(200,4*n)),methods=methods or METHODS.copy())
    p['id']=f'{branch}_{r}_{d.replace("-","")}_n{n}_s{s}_{seed(p):016x}';return p

def make_plan(rows,cfg):
    g=group_rows(rows);contexts=sorted(g);plan=[]
    # Multi-date primary design for all five legacy regions and extended FDIC panel.
    # The same seed block is reused across dates; dates are fixed contexts.
    for r,d in contexts:
        sizes=[10,25,50,100,250,500,1000,2000] if r=='US_FDIC' else [10,25,50,100,250,500,1000]
        # Full snapshot population used only via without-replacement subsamples; no replicated banks.
        for n in sizes:
            if n>len(g[r,d]):continue
            # Dense large cases dominate runtime; evaluate 12 rather than 24 seeds at n>=250, fixed ex ante.
            ns=cfg['core_seeds'] if n==10 else max(24,cfg['core_seeds']*3//4) if n<=100 else max(12,cfg['core_seeds']*3//8)
            # Primary core fixed budget 4n; paired n-scaling, no post-hoc filtering.
            for s in range(ns):plan.append(case(cfg,'core',r,d,n,s))
    # Budget x neighbour x cap diagnostic: same underlying bank sample and shock seeds
    # across interventions, and paired fixed/scale-adjusted budgets.
    anchor_dates={r:sorted(d for rr,d in contexts if rr==r) for r in sorted({r for r,d in contexts})}
    anchors=[(r,ds[len(ds)//2]) for r,ds in anchor_dates.items()]
    for r,d in anchors:
        for n in (10,50,250,1000):
            if n>len(g[r,d]):continue
            for s in range(1000,1000+cfg['mechanism_seeds']):
                for b in sorted(set([200,max(200,4*n),max(200,16*n)])):
                    for k in (2,8,32):
                        # Keep full factorial for budget and graph-neighbour restriction.
                        plan.append(case(cfg,'budget_neighbors',r,d,n,s,{'neighbors':k},b, ['no_pool','random','static_sparse','dense','adaptive']))
                for cap in (2,6):
                    plan.append(case(cfg,'coalition_cap',r,d,n,s,{'cap':cap},max(200,4*n),['no_pool','static_sparse','dense','adaptive','dense_relaxed']))
    # Structural sensitivity: separately control network topology and degree;
    # common random bank samples and shock seeds. Cross topology with degree and correlation.
    for r,d in anchors:
        for n in (10,50,250):
            if n>len(g[r,d]):continue
            for s in range(2000,2000+cfg['sensitivity_seeds']):
                for topology in ('random','modular','core_periphery','assortative'):
                    for degree in (2,8,32):
                        if degree>=n and degree!=8:continue
                        for rho in (.0,.8):
                            plan.append(case(cfg,'structure',r,d,n,s,{'topology':topology,'degree':degree,'rho':rho},max(200,4*n),['no_pool','static_sparse','dense','adaptive','adaptive_local','adaptive_no_expand']))
                for sev,rho in ((.02,.25),(.16,.25),(.30,.25),(.08,.0),(.08,.8)):
                    plan.append(case(cfg,'shock',r,d,n,s,{'severity':sev,'rho':rho},max(200,4*n),['no_pool','static_sparse','dense','adaptive','dense_relaxed']))
                for fee,comp in ((0.,.25),(.01,.25),(.05,.25),(.002,0.),(.002,1.)):
                    plan.append(case(cfg,'economics',r,d,n,s,{'fee':fee,'comp_cap':comp},max(200,4*n),['no_pool','static_sparse','dense','adaptive','dense_relaxed']))
                plan.append(case(cfg,'economics',r,d,n,s,{'settlement':'minimal'},max(200,4*n),['no_pool','static_sparse','dense','adaptive','dense_relaxed']))
                for due,reserve,mob,ib in ((.08,.7,.045,.12),(.25,.7,.045,.12),(.14,.35,.045,.12),(.14,.7,.015,.12),(.14,.7,.045,.03),(.14,.7,.045,.35)):
                    plan.append(case(cfg,'liquidity',r,d,n,s,{'due':due,'reserve':reserve,'mobilization':mob,'interbank':ib},max(200,4*n),['no_pool','static_sparse','dense','adaptive','dense_relaxed']))
    # Exact economic vs voluntary participation vs search gaps.
    for r,d in anchors:
        for n in (6,8):
            for s in range(3000,3000+(cfg['oracle_seeds'] if n==6 else max(3,cfg['oracle_seeds']//2))):
                for sev in (.04,.16):
                    plan.append(case(cfg,'oracle',r,d,n,s,{'severity':sev},400,['no_pool','random','static_sparse','dense','adaptive','dense_relaxed']))
        for n in (10,50,250):
            if n>len(g[r,d]):continue
            for s in range(4000,4000+cfg['strategy_seeds']):
                for noise in (0.,.15,.35):
                    plan.append(case(cfg,'strategic',r,d,n,s,{'noise':noise},max(200,4*n),['no_pool','dense','adaptive']))
    require(len({c['id'] for c in plan})==len(plan),'Duplicate case IDs')
    # Deterministic shuffle spreads work across strata, same plan on resume.
    return sorted(plan,key=lambda c:seed('schedule',c['id']))

def pilot_plan(rows,cfg,plan):
    g=group_rows(rows);cases=[]
    for n in sorted(set(c['n'] for c in plan)):
        candidates=[c for c in plan if c['n']==n and c['branch']=='core']
        if candidates:
            src=next((x for x in candidates if x['region']=='US_FDIC'),candidates[0]);cases.append(case(cfg,'pilot',src['region'],src['date'],n,900001,{'severity':.16},min(src['budget'],500),METHODS.copy()))
    # Pilot worst supported budget and exact/strategic runtime classes.
    for branch in ('budget_neighbors','oracle','strategic','structure'):
        cs=[c for c in plan if c['branch']==branch]
        if cs:
            src=max(cs,key=lambda x:(x['n'],x['budget']));p=dict(src);p['seed']=900002;p['id']='pilot_'+src['id'];p['pilot_class']=branch;p['budget']=min(p['budget'],500) if branch!='oracle' else p['budget'];cases.append(p)
    return cases
