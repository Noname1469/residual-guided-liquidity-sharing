"""Post-hoc exact-dyadic residual certificates for selected full R2 decisions.
Frozen model is imported, never modified. Selection precedes certificate outcomes.
All certificate algebra uses arbitrary-precision integers and Fraction.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,argparse
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'revisions/r2'))
import numpy as np
from rabita.model import Problem
from rabita.plan import group_rows
from rabita.v6model import evaluate
RUN=BASE/'results/r2/full_r2_NEW'
OUT=BASE/'review/r3/precision'
OUT.mkdir(exist_ok=True,parents=True)
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frac(x):return F(float(x))
def number(x):return {'fraction':str(x),'approx':float(x)}
def dyadic(a,k):
    flat=[]
    for x in np.asarray(a).flat:
        n,d=float(x).as_integer_ratio();shift=k-(d.bit_length()-1)
        if shift<0:raise ValueError('Insufficient exact input scale')
        flat.append(n<<shift)
    return np.array(flat,dtype=object).reshape(np.shape(a))

def select():
    chosen={};edges=defaultdict(list);improve=[];ir=[];diff=0
    def add(cid,a,why):chosen.setdefault((cid,a),set()).add(why)
    cases={}
    for path in sorted(RUN.glob('*_diagnostic_0_residual.json')):
        r=load(path);cid=r['case']['id'];cases[cid]=r['case']
        t=load(RUN/(cid+'_diagnostic_0_transfer.json'))
        for re,te in zip(r['events'],t['events']):
            assert (re['attempt'],re['group'])==(te['attempt'],te['group'])
            if re['rejected']!=te['rejected']:add(cid,re['attempt'],'all_residual_transfer_differences');diff+=1
        for m in ['transfer','capped','residual']:
            q=r if m=='residual' else t if m=='transfer' else load(RUN/(cid+'_diagnostic_0_capped.json'))
            for e in q['events']:edges[m,e['rejected']].append((abs(e['pruning_margin']),cid,e['attempt']))
        w=load(RUN/(cid+'_diagnostic_0_warm.json'))
        for e in w['events']:
            improve.append((abs(e['computed_gain']-1e-12),cid,e['attempt']))
            ir.append((abs(e['min_member_slack']),cid,e['attempt']))
    for (m,side),lst in edges.items():
        for _,cid,a in sorted(lst)[:5]:add(cid,a,f'five_closest_{m}_pruning_boundary_rejected_{side}')
    for _,cid,a in sorted(improve)[:5]:add(cid,a,'five_closest_improvement_threshold')
    for _,cid,a in sorted(ir)[:5]:add(cid,a,'five_closest_member_slack')
    assert diff==89
    jobs=[{'case':cases[cid],'attempt':a,'selection':sorted(reasons)} for (cid,a),reasons in sorted(chosen.items())]
    save(OUT/'SELECTION.json',{'differential_events':diff,'unique_decisions':len(jobs),'cases':len({j['case']['id'] for j in jobs}),'policy':'All 89 differences; five closest pruning margins on each side per method; five closest improvement margins and member slacks; deduplicate by case and attempt. Post-hoc diagnostic selection, not prevalence estimation.','jobs':jobs})
    print('SELECTION',len(jobs),'cases',len({j['case']['id'] for j in jobs}),flush=True)

class Certificate:
    def __init__(self,p,k):
        self.p=p;self.k=k;self.scale=1<<k
        self.pk=max((float(x).as_integer_ratio()[1].bit_length()-1 for x in p.P.data),default=0)
        self.ps=1<<self.pk;self.pv=dyadic(p.P.data,self.pk);self.pt=p.P.T.tocsr();self.ptv=dyadic(self.pt.data,self.pk)
        self.b=dyadic(p.b,k);self.den=F(int(sum(self.b)),self.scale)
        row=np.array([sum(self.pv[p.P.indptr[i]:p.P.indptr[i+1]]) for i in range(p.n)],dtype=object)
        self.a=int(max(row));assert self.a<self.ps
        self.w=self.ps-row;self.alpha=F(self.a,self.ps);self.lam=frac(p.case['distress'])
        self.cache={}
    def inc(self,q):
        z=np.empty(q.shape,dtype=object)
        for i in range(self.p.n):
            s,t=self.pt.indptr[i:i+2]
            z[:,i]=(q[:,self.pt.indices[s:t]]*self.ptv[s:t]).sum(axis=1)
        return z
    def value(self,e,fee,q,steps=6):
        key=hashlib.sha256(e.tobytes()+fee.tobytes()+q.tobytes()).hexdigest()
        if key in self.cache:return self.cache[key]
        ee=dyadic(e,self.k);ff=dyadic(fee,self.k);z=dyadic(q,self.k);bb=self.b*self.ps
        for _ in range(steps):
            incoming=self.inc(z);phi=np.minimum(bb,np.maximum(ee*self.ps+incoming,0));z=phi//self.ps
        incoming=self.inc(z);phi=np.minimum(bb,np.maximum(ee*self.ps+incoming,0))
        residual=np.abs(phi-z*self.ps).sum(axis=1)
        # ||q-p*||_1 <= ||Phi(q)-q||_1/(1-alpha), separately per scenario.
        error=F(int(sum(residual)),len(e)*self.scale*(self.ps-self.a))
        objective=F(int(((self.b-z)*self.w).sum()+sum(ff)*self.ps),len(e)*self.scale*self.ps)/self.den
        objerr=error/self.den  # external weights in [0,1].
        # Utilities are max(e+P^T q-q,0)-lambda*(b-q).
        u=np.maximum(ee*self.ps+incoming-z*self.ps,0)
        assert self.lam.denominator==1
        u-=self.lam.numerator*(self.b-z)*self.ps
        means=[F(int(x),len(e)*self.scale*self.ps) for x in u.sum(axis=0)]
        uerr=(1+self.alpha+self.lam)*error
        result={'objective':objective,'objective_error':objerr,'utility':means,'utility_error':uerr,'residual_error':error,'steps':steps}
        self.cache[key]=result;return result
    def bounds(self,old,new,cost,moved):
        q=dyadic(old['p'],self.k);e0=dyadic(old['e'],self.k);e1=dyadic(new['e'],self.k);inc=self.inc(q)
        r0=np.minimum(self.b*self.ps,np.maximum(e0*self.ps+inc,0))-q*self.ps
        r1=np.minimum(self.b*self.ps,np.maximum(e1*self.ps+inc,0))-q*self.ps
        fee=dyadic(cost,self.k);mv=dyadic(moved,self.k)
        den=frac(self.p.den) # exact value of implementation's represented normalizer
        residual=F(int(np.maximum(r1,0).sum()+np.maximum(-r0,0).sum()-sum(fee)*self.ps),len(fee)*self.scale*self.ps)/den
        transfer=F(int(sum(mv-fee)),len(fee)*self.scale)/den
        return {'residual':residual,'transfer':transfer}

def reconstruct(p,w,attempt):
    pt=p.P.T.tocsr();groups=[]
    old=evaluate(p,[],p.obs_train.copy(),np.zeros(len(p.obs_train)),p.trainbase['p'],pt,False)
    for when,g,obj in w['trace']:
        if when>=attempt:break
        ix,delta,cost,_=p.movement(g,p.obs_train,p.obs_train,p.trainbase['incoming']);e=old['e'].copy();e[:,ix]=np.maximum(e[:,ix]+delta,0)
        groups.append(g);old=evaluate(p,groups,e,old['fee']+cost,old['p'],pt,False)
        assert abs(old['objective']-obj)<1e-13
    ev=w['events'][attempt-1];g=ev['group'];assert ev['attempt']==attempt
    ix,delta,cost,moved=p.movement(g,p.obs_train,p.obs_train,p.trainbase['incoming']);e=old['e'].copy();e[:,ix]=np.maximum(e[:,ix]+delta,0)
    new=evaluate(p,groups+[g],e,old['fee']+cost,old['p'],pt,False)
    assert abs(old['objective']-new['objective']-ev['computed_gain'])<1e-13
    # Current batch has at most 32 attempts; only saved pre-target candidates can be incumbent-best.
    batch=max(4,min(32,p.case['budget']//8));start=((attempt-1)//batch)*batch
    candidates=[x for x in w['events'][start:attempt-1] if x['candidate_ir'] and x['computed_gain']>1e-12]
    best=old;bestg=None
    if candidates:
        chosen=min(candidates,key=lambda x:(-x['computed_gain'],x['group']));bestg=chosen['group']
        ix,delta,fee,_=p.movement(bestg,p.obs_train,p.obs_train,p.trainbase['incoming']);be=old['e'].copy();be[:,ix]=np.maximum(be[:,ix]+delta,0)
        best=evaluate(p,groups+[bestg],be,old['fee']+fee,old['p'],pt,False)
    assert abs(old['objective']-best['objective']-ev['threshold'])<1e-13
    return groups+[g],old,new,best,cost,moved,bestg

def do_case(cid):
    jobs=[j for j in load(OUT/'SELECTION.json')['jobs'] if j['case']['id']==cid];c=jobs[0]['case']
    panel=group_rows(load(BASE/'revisions/r2/inputs/D0_PANEL.json'));p=Problem(panel[c['region'],c['date']],c,c['train'],c['test'])
    raw={m:load(RUN/(cid+'_diagnostic_0_'+m+'.json')) for m in ['warm','transfer','capped','residual']};w=raw['warm']
    assert [x['bank'] for x in p.banks]==w['bank_ids']
    engines={k:Certificate(p,k) for k in [256,384]};records=[]
    for job in jobs:
        a=job['attempt'];path=OUT/'decisions'/f'{cid}_{a}.json'
        if path.exists() and load(path).get('certificate_version')==2:records.append(load(path));continue
        groups,old,new,best,cost,moved,bestg=reconstruct(p,w,a);ev=w['events'][a-1]
        results={}
        for k,engine in engines.items():
            ov=engine.value(old['e'],old['fee'],old['p']);nv=engine.value(new['e'],new['fee'],new['p']);bv=engine.value(best['e'],best['fee'],best['p'])
            gain=ov['objective']-nv['objective'];ge=ov['objective_error']+nv['objective_error']
            threshold=ov['objective']-bv['objective'];te=ov['objective_error']+bv['objective_error']
            advantage=bv['objective']-nv['objective'];ae=bv['objective_error']+nv['objective_error']
            bounds=engine.bounds(old,new,cost,moved)
            base=engine.value(p.obs_train,np.zeros(len(p.obs_train)),p.trainbase['p'])
            utility_gain=[x-y for x,y in zip(nv['utility'],base['utility'])]
            utility_error=nv['utility_error']+base['utility_error']
            surplus=[]
            for group in groups:
                caps=[frac(p.case['comp_cap']*max(p.eq[i],0)) for i in group]
                low=sum(min(utility_gain[i]-utility_error,cap) for i,cap in zip(group,caps))
                high=sum(min(utility_gain[i]+utility_error,cap) for i,cap in zip(group,caps))
                surplus.append((low,high))
            ir='feasible' if all(x>=0 for x,y in surplus) else 'infeasible' if any(y<0 for x,y in surplus) else 'unresolved'
            member_ids=sorted({i for g in groups for i in g})
            slack=min(utility_gain[i]+frac(new['comp'][i]) for i in member_ids)
            decisions={}
            for m in ['transfer','capped','residual']:
                e=raw[m]['events'][a-1];ub=bounds.get(m,frac(e['bound']))
                low=threshold-te-frac(1e-8)-ub;high=threshold+te-frac(1e-8)-ub
                classification='reject' if low>0 else 'retain' if high<=0 else 'unresolved'
                # This check needs no IR assumption: a rejected candidate cannot beat current best.
                safe=bool(advantage+ae<0 or gain+ge<=frac(1e-12)) if e['rejected'] else None
                decisions[m]={'recorded_rejected':e['rejected'],'certified_predicate':classification,'predicate_matches':classification==('reject' if e['rejected'] else 'retain'),'no_false_pruning_objective_certificate':safe,'exact_bound':number(ub),'bound_minus_gain_lower':number(ub-gain-ge),'pruning_margin_interval':[number(low),number(high)],'bound_float_error':number(abs(ub-frac(e['bound'])))}
            results[str(k)]={'gain_interval':[number(gain-ge),number(gain+ge)],'best_advantage_interval':[number(advantage-ae),number(advantage+ae)],'threshold_interval':[number(threshold-te),number(threshold+te)],'gain_float_error_upper':number(abs(gain-frac(ev['computed_gain']))+ge),'gain_interval_width':number(2*ge),'decisions':decisions,'reference_ir':ir,'ir_matches':ir==('feasible' if ev['candidate_ir'] else 'infeasible'),'minimum_coalition_surplus_interval':[number(min(x for x,y in surplus)),number(min(y for x,y in surplus))],'minimum_member_slack_fixed_float_comp_interval':[number(slack-utility_error),number(slack+utility_error)]}
        r={'certificate_version':2,'case':cid,'attempt':a,'n':c['n'],'noise':c['noise'],'selection':job['selection'],'group':ev['group'],'committed_plus_candidate':groups,'batch_best_group':bestg,'float_ir':ev['candidate_ir'],'precision':results,'scope':'Exact dyadic inputs; 256/384-bit fixed-point iterates plus exact rational contraction residual enclosures. No global interval certificate for data construction or policy.'}
        r['precision_intervals_overlap']=max(F(results[str(k)]['gain_interval'][0]['fraction']) for k in engines)<=min(F(results[str(k)]['gain_interval'][1]['fraction']) for k in engines)
        save(path,r);records.append(r);print(cid,a,'CERTIFIED',flush=True)
        # Cache only between nearby decisions in this case, not across full dataset.
    return len(records)

def summarize():
    selection=load(OUT/'SELECTION.json');rs=[load(p) for p in sorted((OUT/'decisions').glob('*.json'))]
    assert len(rs)==selection['unique_decisions']
    bad=[];safe=0;predicate=0;maxerr=0.;width=0.;ir_issues=[];negative_slacks=[]
    for r in rs:
        if not r['precision_intervals_overlap']:bad.append([r['case'],r['attempt'],'precision_disagreement'])
        for k,v in r['precision'].items():
            if not v['ir_matches']:ir_issues.append([r['case'],r['attempt'],k,r['float_ir'],v['reference_ir'],v['minimum_coalition_surplus_interval']])
            if r['float_ir'] and v['minimum_member_slack_fixed_float_comp_interval'][1]['approx']<0:negative_slacks.append([r['case'],r['attempt'],k,v['minimum_member_slack_fixed_float_comp_interval']])
            maxerr=max(maxerr,v['gain_float_error_upper']['approx']);width=max(width,v['gain_interval_width']['approx'])
            for m,d in v['decisions'].items():
                predicate+=1
                if not d['predicate_matches']:bad.append([r['case'],r['attempt'],k,m,'predicate',d['certified_predicate']])
                if d['recorded_rejected']:
                    safe+=1
                    if not d['no_false_pruning_objective_certificate']:bad.append([r['case'],r['attempt'],k,m,'objective_not_certified'])
                if d['bound_minus_gain_lower']['approx']<0:bad.append([r['case'],r['attempt'],k,m,'bound_not_certified'])
    summary={'status':'PASS' if not bad and not ir_issues and not negative_slacks else 'REVIEW_REQUIRED','pruning_status':'PASS' if not bad else 'REVIEW_REQUIRED','selected_decisions':len(rs),'differential_decisions':sum('all_residual_transfer_differences' in r['selection'] for r in rs),'cases':len({r['case'] for r in rs}),'precisions_bits':[256,384],'predicate_checks':predicate,'rejected_objective_checks':safe,'max_gain_float_error_upper':maxerr,'max_gain_interval_width':width,'issues':bad,'ir_issues':ir_issues,'accepted_negative_fixed_comp_slacks':negative_slacks,'scope':'Selected decision certificates; not global numerical or policy validation'}
    save(OUT/'SUMMARY.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--select',action='store_true');ap.add_argument('--case');ap.add_argument('--all',action='store_true');ap.add_argument('--summarize',action='store_true');args=ap.parse_args()
    (OUT/'decisions').mkdir(exist_ok=True)
    if args.select:select()
    if args.case:do_case(args.case)
    if args.all:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        cases=sorted({j['case']['id'] for j in load(OUT/'SELECTION.json')['jobs']})
        with ProcessPoolExecutor(max_workers=3) as pool:
            tasks={pool.submit(do_case,c):c for c in cases}
            for task in as_completed(tasks):print('CASE_COMPLETE',tasks[task],task.result(),flush=True)
        summarize()
    if args.summarize:summarize()
