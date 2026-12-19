"""RABITA V6 CORE: integrity gates, v5 replay, locked screening and holdout.
All adverse outcomes retained; scientific readiness is never auto-certified.
"""
import argparse,collections,csv,hashlib,math,os,platform,shutil,subprocess,sys,time,traceback,zipfile,json,random
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from scipy.optimize import linprog
from . import pipeline as old
from .model import solve as oldsolve
from .v6model import solve as newsolve
from .v6data import prepare
from .plan import case,group_rows
from .util import atomic,load,sha,seed,require,utc

ANCHORS=['2008-12-31','2020-06-30','2025-06-30']
A_METHODS=['no_pool','dense','adaptive','dense_warm','dense_bound','adaptive_bound']
M_METHODS=['no_pool','dense_bound','dense_bound_robust']
def dispatch(rows,c):return newsolve(rows,c) if c.get('v6_core') else oldsolve(rows,c)
old.solve=dispatch

def make(cfg,branch,d,n,s,beta,budget,methods,params=None):
    p={'interbank':beta};p.update(params or {});c=case(cfg,branch,'US_FDIC',d,n,s,p,budget,methods.copy());c['v6_core']=True;return c

def order(cs):
    require(len({x['id'] for x in cs})==len(cs),'Duplicate plan ids');return sorted(cs,key=lambda x:seed('v6schedule',x['id']))
def frozen(run,name,obj):
    p=run/name
    if p.exists():require(load(p)==obj,'Frozen artifact mismatch: '+name)
    else:atomic(p,obj)
    return obj

def plans(cfg,beta):
    a=[];m=[];s=[];o=[];nseed=cfg['screen_seeds'];ms=cfg['mechanism_screen_seeds']
    for d in ANCHORS:
        for n in (10,25,50,100,250,500,1000,2000):
            for k in range(nseed):
                for b in sorted(set([200,max(200,4*n)])):
                    a.append(make(cfg,'algorithm',d,n,100000+k,beta,b,A_METHODS))
                if n in (100,500,1000,2000) and k<12:
                    a.append(make(cfg,'algorithm',d,n,100000+k,.12,max(200,4*n),A_METHODS))
        for n in (100,500,1000):
            if d==ANCHORS[1]:
                for k in range(12):a.append(make(cfg,'algorithm_budget_stress',d,n,101000+k,beta,16*n,A_METHODS))
        for n in (10,50,250):
            for k in range(ms):m.append(make(cfg,'mechanism',d,n,200000+k,beta,200,M_METHODS,{'noise':(0.,.15,.35)[k%3]}))
        # Single-factor interventions, same seeds across each parameter. No selection using heldout.
        variants=[{'distress':x} for x in (0.,.5,1.,1.5,3.)]+[{'fee':x} for x in (0.,.01,.05)]+[{'comp_cap':x} for x in (0.,.05,1.)]+[{'topology':x} for x in ('random','core_periphery','assortative')]+[{'degree':2},{'degree':32},{'rho':0.},{'rho':.8},{'severity':.02},{'severity':.30},{'due':.08},{'due':.25},{'reserve':.35},{'mobilization':.015},{'cap':2},{'cap':6},{}]
        for n in (50,250):
            for k in range(12):
                for v in variants:s.append(make(cfg,'sensitivity',d,n,300000+k,beta,max(200,4*n),['no_pool','dense_bound','dense_bound_robust','dense_relaxed'],v))
        for n,ns in ((6,24),(8,12),(10,4)):
            for k in range(ns):o.append(make(cfg,'oracle',d,n,400000+k,beta,400,['no_pool','dense_warm','dense_bound','adaptive_bound','dense_relaxed']))
    return order(a),order(m),order(s),order(o)

def confirm_plan(cfg,beta,chosen):
    p=[];m=[]
    for d in cfg['holdout_dates']:
        for n in (1000,2000):
            for k in range(cfg['confirm_seeds']):p.append(make(cfg,'confirm',d,n,500000+k,beta,4*n,['no_pool','dense','dense_warm',chosen]))
        for n in (50,250):
            for k in range(32):m.append(make(cfg,'mechanism',d,n,600000+k,beta,200,M_METHODS,{'noise':(0.,.15,.35)[k%3]}))
    return order(p),order(m)

def load_output(folder,c):
    p=folder/(c['id']+'.json');r=load(p.with_suffix('.receipt.json'));require(r['case']==c and r['sha256']==sha(p),'Case receipt mismatch '+c['id']);o=load(p);require(o['case']==c,'Case binding mismatch');return o

def compare(a,b):
    require(a['case']==b['case'] and a['bank_ids']==b['bank_ids'],'replay sample mismatch');x={m['method']:m for m in a['results']};y={m['method']:m for m in b['results']};require(set(x)==set(y),'replay methods differ');err=0.
    for name in x:
        v,w=x[name],y[name];require(v['groups']==w['groups'] and v['search_calls']==w['search_calls'],'replay partition or call mismatch '+a['case']['id']+' '+name)
        for k in ('loss_vector','objective_vector','mean_utility','comp','train_objective'):
            e=float(np.max(np.abs(np.asarray(v[k])-np.asarray(w[k]))));err=max(err,e);require(e<=1e-8,'replay numeric difference '+a['case']['id']+' '+name+' '+k)
        for k in ('candidate_attempts','pruned_candidates'):
            if k in v:require(v[k]==w[k],'replay counter mismatch')
    if 'strategy' in a:
        require(len(a['strategy'])==len(b['strategy']),'replay strategy count')
        for x,y in zip(a['strategy'],b['strategy']):
            require(x['target']==y['target'] and x['method']==y['method'] and x['selected_misreport']==y['selected_misreport'],'replay strategy selection mismatch')
            require(abs(x['heldout_gain_asset_bp']-y['heldout_gain_asset_bp'])<1e-5,'replay strategic utility mismatch')
    return err

def reproduce(root,run,d0,cfg):
    zpath=root/'evidence/V5_REPRODUCTION_SAMPLE.zip'
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist();plan=[json.loads(z.read(n))['case'] for n in names];require(len(plan)==cfg['reproduction_count'],'V5 sample count');frozen(run,'REPRODUCTION_PLAN.json',plan)
        old.run_cases(run,d0,plan,run/'reproduce',min(cfg['workers'],8));errors=[]
        for name,c in zip(names,plan):errors.append(compare(json.loads(z.read(name)),load_output(run/'reproduce',c)))
    atomic(run/'REPRODUCTION_REPORT.json',{'status':'PASS','cases':len(plan),'max_absolute_error':max(errors),'scope':'same v5 implementation and frozen D0 sample; not an independent mathematical model'})

def choose(run,plan,beta):
    choices=[]
    for method in ('dense_bound','adaptive_bound'):
        q=[];c=[];g=[];ref=[]
        for x in plan:
            if x['n'] not in (1000,2000) or x['budget']!=4*x['n'] or x['interbank']!=beta:continue
            y={r['method']:r for r in load_output(run/'screen_algorithm',x)['results']};v=y[method];b=y['dense_warm'];q.append(v['gain_bp']-.95*b['gain_bp']);c.append(math.log(max(v['cpu_seconds'],1e-9)/max(b['cpu_seconds'],1e-9)));g.append(v['gain_bp']);ref.append(b['gain_bp'])
        require(q,'No algorithm selection strata');choices.append({'method':method,'mean_quality_margin_bp':float(np.mean(q)),'mean_log_cpu_ratio':float(np.mean(c)),'gain_bp':float(np.mean(g)),'reference_gain_bp':float(np.mean(ref)),'cases':len(q)})
    eligible=[x for x in choices if x['mean_quality_margin_bp']>=0 and x['gain_bp']>1 and x['reference_gain_bp']>1]
    winner=min(eligible,key=lambda x:(x['mean_log_cpu_ratio'],x['method'])) if eligible else max(choices,key=lambda x:(x['mean_quality_margin_bp'],-x['mean_log_cpu_ratio'],x['method']))
    return {'selected':winner['method'],'candidates':choices,'selection_criterion':'D0 calibrated n=1000/2000 budget=4n; if mean quality margin>=0 and both gains>1bp, choose minimum log CPU ratio; else choose maximum quality margin. No holdout results used.','screening_target_met':bool(eligible),'time_measurement_note':'CPU measured with both proposal generation and heldout evaluation; no equal actual wall-time stopping rule.'}

def finite_trade(run):
    # Separate illustrative finite-type two-agent mechanism; randomized allocation x and expected payment p.
    cs=[0.,.25,.5,.75,1.];vs=cs;N=len(cs)*len(vs);ix=lambda i,j:i*len(vs)+j
    obj=np.zeros(2*N);base=[];ir=[];ic=[]
    for i,c in enumerate(cs):
        for j,v in enumerate(vs):
            k=ix(i,j);obj[k]=-(v-c)/N
            r=np.zeros(2*N);r[k]=-1;r[N+k]=1;base.append(r) # p<=x (unit payment cap)
            r=np.zeros(2*N);r[k]=c;r[N+k]=-1;ir.append(r)
            r=np.zeros(2*N);r[k]=-v;r[N+k]=1;ir.append(r)
            for i2 in range(len(cs)):
                if i2!=i:
                    l=ix(i2,j);r=np.zeros(2*N);r[k]=c;r[N+k]=-1;r[l]=-c;r[N+l]=1;ic.append(r)
            for j2 in range(len(vs)):
                if j2!=j:
                    l=ix(i,j2);r=np.zeros(2*N);r[k]=-v;r[N+k]=1;r[l]=v;r[N+l]=-1;ic.append(r)
    out=[]
    for name,A in [('resource',base),('IR_BB',base+ir),('DSIC_IR_BB',base+ir+ic)]:
        lp=linprog(obj,A_ub=np.asarray(A),b_ub=np.zeros(len(A)),bounds=[(0,1)]*(2*N),method='highs');require(lp.success,'toy LP failed');out.append({'model':name,'expected_surplus':float(-lp.fun),'allocation':lp.x[:N].reshape(len(cs),len(vs)).tolist(),'payment':lp.x[N:].reshape(len(cs),len(vs)).tolist()})
    require(out[0]['expected_surplus']+1e-8>=out[1]['expected_surplus']>=out[2]['expected_surplus']-1e-8,'toy optimum nesting')
    atomic(run/'FINITE_TYPE_TOY.json',{'scope':'illustrative bilateral trade toy, not DSIC proof for RABITA','cost_types':cs,'value_types':vs,'prior':'independent uniform','results':out})

def pilot_plan(cfg,beta,a,m,s,o):
    pp=[]
    for n in (10,25,50,100,250,500,1000,2000):
        c=make(cfg,'pilot',ANCHORS[1],n,900000,beta,max(200,4*n),A_METHODS);c['pilot_class']='algorithm';c['shadow']=n<=50;pp.append(c)
    for n in (10,50,250):
        c=make(cfg,'mechanism',ANCHORS[1],n,900001,beta,200,M_METHODS,{'noise':.15});c['pilot_class']='mechanism';pp.append(c)
    for n in (6,8,10):
        c=make(cfg,'oracle',ANCHORS[1],n,900002,beta,400,['no_pool','dense_warm','dense_bound','adaptive_bound','dense_relaxed']);c['pilot_class']='oracle';c['shadow']=n<=8;pp.append(c)
    return pp

def estimate(run,pp,plans,cfg):
    measured=[]
    for c in pp:
        z=load_output(run/'pilot',c);r=load((run/'pilot'/(c['id']+'.receipt.json')));measured.append({'n':c['n'],'branch':c['pilot_class'],'budget':c['budget'],'wall_seconds':r['wall_seconds'],'method_cpu':{x['method']:x['cpu_seconds'] for x in z['results']},'calls':sum(x['search_calls'] for x in z['results'])})
    by={};total=0.
    for name,plan in plans.items():
        t=0.
        for c in plan:
            typ='mechanism' if c['branch']=='mechanism' else 'oracle' if c['branch']=='oracle' else 'algorithm';z=min([r for r in measured if r['branch']==typ],key=lambda x:abs(math.log(x['n']/c['n'])))
            # Exact representative oracle and mechanism costs; full-sized algorithm pilot includes more methods than confirm.
            if typ=='algorithm':
                secs=sum(z['method_cpu'].get(m,max(z['method_cpu'].values())) for m in c['methods']);secs=max(.05,secs)*max(.25,c['budget']/z['budget'])*max(.5,c['n']/z['n'])
            else:secs=z['wall_seconds']
            t+=secs
        by[name]=t/cfg['workers']/3600;total+=by[name]
    atomic(run/'RUNTIME_ESTIMATE.json',{'nominal_hours':total,'broad_range_hours':[total*.5,total*3],'by_stage_nominal_hours':by,'workers':cfg['workers'],'pilot':measured,'scope':'New V6 core stages only; v5 reproduction, source gate, replay and packaging add time; extrapolation not guarantee.'})

def statistics(run,stages,chosen,cfg):
    out=run/'report';out.mkdir(exist_ok=True);fields=['stage','id','branch','region','date','n','seed','budget','interbank','topology','degree','cap','rho','severity','distress','fee','comp_cap','due','reserve','mobilization','noise','method','gain_bp','loss_gain_bp','objective','mean_loss','cvar95','defaults','fee_cost','transfer','member_ir_fraction','all_ir_fraction','search_calls','candidate_attempts','pruned_candidates','shadow_calls','accepted_groups','member_count','cpu_seconds','wall_seconds','train_objective','train_ir','partitions','max_bound_violation']
    primary=collections.defaultdict(dict);strategic=[];oracles=[];manifest=[];summ=collections.defaultdict(list);mech_pair=collections.defaultdict(lambda:collections.defaultdict(list))
    with (out/'ALL_CASE_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for stage,plan in stages.items():
            folder=run/stage;require(len([p for p in folder.glob('*.json') if not p.name.endswith('.receipt.json')])==len(plan),'Case count mismatch '+stage)
            for c in plan:
                o=load_output(folder,c);by={x['method']:x for x in o['results']};expected=set(c['methods'])|({'exact_relaxed','exact_ir'} if c['branch']=='oracle' else set());require(set(by)==expected and len(by)==len(o['results']),'Method coverage mismatch');manifest.append({'stage':stage,'id':c['id'],'sha256':sha(folder/(c['id']+'.json')),'methods':len(by)})
                for x in o['results']:
                    d={k:c[k] for k in fields if k in c};d.update({k:x[k] for k in fields if k in x and k!='fee'});d['stage']=stage;d['fee_cost']=x['fee'];w.writerow(d)
                    summ[(stage,c['n'],x['method'])].append([x['gain_bp'],x['cpu_seconds'],x['search_calls'],x.get('pruned_candidates',0),x['member_ir_fraction'],x['cvar95']])
                if stage=='confirm':
                    a=by[chosen];b=by['dense_warm'];key=(c['n'],c['seed']);primary[key][c['date']]=[a['gain_bp']-.95*b['gain_bp'],math.log(max(a['cpu_seconds'],1e-9)/max(b['cpu_seconds'],1e-9)),a['gain_bp'],b['gain_bp']]
                if c['branch']=='mechanism':
                    for x in o['strategy']:strategic.append({'stage':stage,'id':c['id'],'n':c['n'],'date':c['date'],'seed':c['seed'],**x})
                    paired=collections.defaultdict(dict)
                    for x in o['strategy']:paired[x['target']][x['method']]=x
                    a,b=by['dense_bound_robust'],by['dense_bound'];r=[]
                    for target,dd in paired.items():
                        require(set(dd)=={'dense_bound','dense_bound_robust'},'Unpaired strategic target');x=dd['dense_bound_robust']['heldout_gain_asset_bp'];y=dd['dense_bound']['heldout_gain_asset_bp'];r.append([max(0.,x),max(0.,y),float(x>1),float(y>1),x,y])
                    require(r,'Missing strategic target');mech_pair[(stage,c['n'])][c['seed']].append([a['gain_bp'],b['gain_bp'],a['gain_bp']-.9*b['gain_bp'],a['member_ir_fraction']-b['member_ir_fraction'],*np.mean(r,axis=0)])
                if c['branch']=='oracle':
                    a=by['exact_relaxed']['train_objective'];b=by['exact_ir']['train_objective'];base=by['no_pool']['train_objective'];oracles.append({'id':c['id'],'n':c['n'],'economic_potential_bp':(base-a)*1e4,'participation_gap_bp':(b-a)*1e4,'dense_bound_search_gap_bp':(by['dense_bound']['train_objective']-b)*1e4,'partitions':by['exact_ir']['partitions']})
    alpha=.0125;tests=[]
    for n in (1000,2000):
        vals=[]
        for (nn,s),d in sorted(primary.items()):
            if nn==n:require(set(d)==set(cfg['holdout_dates']),'Unbalanced holdout seed block');vals.append(np.mean(list(d.values()),axis=0))
        require(len(vals)==cfg['confirm_seeds'],'Incorrect seed blocks');v=np.asarray(vals);mu=v.mean(axis=0);se=v.std(axis=0,ddof=1)/math.sqrt(len(v));tcrit=student.ppf(1-alpha,len(v)-1);lb=float(mu[0]-tcrit*se[0]);ub=float(mu[1]+tcrit*se[1]);p1=float(student.sf(mu[0]/se[0],len(v)-1)) if se[0]>0 else None;p2=float(student.cdf((mu[1]-math.log(.8))/se[1],len(v)-1)) if se[1]>0 else None
        R=np.random.default_rng(seed('primary_bootstrap',n));idx=R.integers(len(v),size=(cfg['bootstrap_reps'],len(v)));bm=v[idx].mean(axis=1);tests.append({'n':n,'seed_blocks':len(v),'bootstrap_reps':cfg['bootstrap_reps'],'quality_descriptive_ci95':np.quantile(bm[:,0],[.025,.975]).tolist(),'cpu_ratio_descriptive_ci95':np.exp(np.quantile(bm[:,1],[.025,.975])).tolist(),'dates':cfg['holdout_dates'],'quality_mean_margin_bp':float(mu[0]),'quality_one_sided_lower':lb,'quality_p':p1,'cpu_geomean_ratio':float(math.exp(mu[1])),'cpu_one_sided_upper_ratio':float(math.exp(ub)),'cpu_p':p2,'mean_gain_bp':float(mu[2]),'reference_mean_gain_bp':float(mu[3]),'quality_pass':bool(se[0]>0 and lb>0 and mu[2]>1 and mu[3]>1),'cpu_pass':bool(se[1]>0 and ub<math.log(.8))})
    # Complete descriptive strategic records including negative heldout gain; not max over heldout.
    mech_fields=['robust_gain_bp','nash_gain_bp','robust_minus_90pct_nash_bp','member_ir_violation_difference','robust_positive_part_selected_gain_asset_bp','nash_positive_part_selected_gain_asset_bp','robust_fraction_selected_gain_gt_1bp','nash_fraction_selected_gain_gt_1bp','robust_signed_selected_gain_asset_bp','nash_signed_selected_gain_asset_bp'];mech=[]
    for (stage,n),blocks in sorted(mech_pair.items()):
        v=np.asarray([np.mean(x,axis=0) for _,x in sorted(blocks.items())]);R=np.random.default_rng(seed('mechanism_bootstrap',stage,n));idx=R.integers(len(v),size=(cfg['bootstrap_reps'],len(v)));means=v[idx].mean(axis=1);mech.append({'stage':stage,'n':n,'seed_blocks':len(v),'metrics':{k:{'mean':float(v[:,i].mean()),'ci95':np.quantile(means[:,i],[.025,.975]).tolist()} for i,k in enumerate(mech_fields)},'scope':'descriptive; deviation selected on train, evaluated once on test; fixed targets; not a bound on regret or proof of IC'})
    atomic(out/'MECHANISM_REPORT.json',mech);atomic(out/'STRATEGIC_DIAGNOSTICS.json',strategic);atomic(out/'ORACLE_DIAGNOSTICS.json',oracles)
    with (out/'STRATIFIED_SUMMARIES.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['stage','n','method','cases','mean_gain_bp','mean_cpu_seconds','mean_search_calls','mean_pruned','mean_member_ir_violation','mean_cvar95']);
        for k,v in sorted(summ.items()):w.writerow([*k,len(v),*np.mean(v,axis=0)])
    atomic(run/'CASE_MANIFEST.json',manifest);r={'primary_family':'four one-sided tests, Bonferroni alpha=.0125 each; fixed date average within independent seed blocks; conditional simulation inference, not bank population inference','selected_method':chosen,'strong_reference':'dense_warm (same warm/cached engine, unpruned global proposal pool)','tests':tests,'joint_target_met':all(x['quality_pass'] and x['cpu_pass'] for x in tests),'case_count':len(manifest),'method_results':sum(x['methods'] for x in manifest),'strategy_target_records':len(strategic),'oracle_cases':len(oracles),'scope':'Economic effects within v5 clearing policy with limited FFIEC proxy; abstract settlements; not observed crises, no DSIC claim, not full V6 theory protocol.'};atomic(out/'STATISTICAL_REPORT.json',r);return r

def replay(run,stages,d0,d1,cfg):
    receipts=[]
    for stage,plan in stages.items():
        strata={}
        for c in sorted(plan,key=lambda x:seed('v6replay',x['id'])):strata.setdefault((c['branch'],c['n'],c['date']),c)
        selected=list({c['id']:c for c in list(strata.values())+sorted(plan,key=lambda x:seed('v6replay_extra',x['id']))[:max(12,math.ceil(.025*len(plan)))]}.values());selected=order(selected);frozen(run,'REPLAY_'+stage+'.json',selected)
        folder=run/('replay_'+stage);old.run_cases(run,d1 if stage in ('confirm','confirm_mechanism') else d0,selected,folder,min(8,cfg['workers']))
        for c in selected:receipts.append({'stage':stage,'id':c['id'],'max_error':compare(load_output(run/stage,c),load_output(folder,c))})
    atomic(run/'REPLAY_REPORT.json',{'status':'PASS','cases':len(receipts),'checks':receipts})

def archive(root,run,full):
    dest=root/'results';dest.mkdir(exist_ok=True);kind='RESULTS' if full else 'AUDIT_LITE';p=dest/f'{run.name}_{kind}.zip';temp=p.with_suffix('.tmp');base=[]
    for line in (root/'MANIFEST.sha256').read_text().splitlines():
        _,rel=line.split('  ',1)
        if full or not rel.startswith('inputs/aux/') and rel!='evidence/V5_REPRODUCTION_SAMPLE.zip':base.append(('project/'+rel,root/rel))
    base.append(('project/MANIFEST.sha256',root/'MANIFEST.sha256'));allfiles=[('run/'+str(x.relative_to(run)),x) for x in sorted(run.rglob('*')) if x.is_file() and not x.name.endswith('.tmp') and x.name not in {'PAUSE_REQUESTED','run.lock'}];raw=lambda n:len(n.split('/'))>2 and (n.split('/')[1] in {'screen_algorithm','screen_mechanism','sensitivity','oracle','confirm','confirm_mechanism','pilot','reproduce'} or n.split('/')[1].startswith('replay_'))
    chosen=base+allfiles if full else base+[x for x in allfiles if not raw(x[0])]
    if not full:
        used=sum(x.stat().st_size+512 for _,x in chosen);require(used<360_000_000,'mandatory audit files too large');groups=collections.defaultdict(list)
        for n,x in allfiles:
            if raw(n):groups[(n.split('/')[1],x.name.split('.')[0])].append((n,x))
        # Grouped, deterministic, stage-stratified sampling with original receipts.
        strata=collections.defaultdict(list)
        for key in groups:strata[key[0]].append(key)
        for vals in strata.values():vals.sort(key=lambda x:seed('audit_lite',x))
        k=0
        while any(strata.values()) and k<450:
            for stage in sorted(strata):
                if not strata[stage]:continue
                key=strata[stage].pop();v=groups[key];cost=sum(x.stat().st_size+512 for _,x in v)
                if used+cost<420_000_000:chosen+=v;used+=cost;k+=1
    rec=[]
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for n,x in chosen:
            z.write(x,n,compress_type=zipfile.ZIP_STORED if x.suffix.lower()=='.zip' else zipfile.ZIP_DEFLATED);rec.append({'path':n,'bytes':x.stat().st_size,'sha256':sha(x)})
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps({'kind':kind,'files':rec,'omits_large_auxiliary_sources_and_samples':not full},indent=2))
    with zipfile.ZipFile(temp) as z:
        for x in rec:
            with z.open(x['path']) as f:require(hashlib.file_digest(f,'sha256').hexdigest()==x['sha256'],'archive hash mismatch')
    if not full:require(temp.stat().st_size<500_000_000,'Audit ZIP too large')
    os.replace(temp,p);r={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'complete':True,'kind':kind};atomic(p.with_suffix('.zip.receipt.json'),r);return r

def main(root,run):
    cfg=load(root/'config.json');run.mkdir(parents=True,exist_ok=True)
    try:
        old.state(run,'PREFLIGHT');old.preflight(root,run,cfg)
        frozen(run,'RUN_BINDING.json',{'manifest_sha256':sha(root/'MANIFEST.sha256'),'config_sha256':sha(root/'config.json'),'python':platform.python_version(),'numpy':np.__version__,'scipy':__import__('scipy').__version__})
        old.state(run,'DATA_GATE');gate=run/'data/DATA_GATE.json'
        if gate.is_file() and load(gate).get('status')=='PASS':
            v=load(gate);require(sha(root/'inputs/D0_PANEL.json')==v['d0_sha256'] and sha(run/'data/HOLDOUT_PANEL.json')==v['holdout_sha256'],'Panel hash mismatch');d0=load(root/'inputs/D0_PANEL.json');d1=load(run/'data/HOLDOUT_PANEL.json');cal={'beta_scenario_proxy':v['beta_scenario_proxy']}
        else:
            try:d0,d1,cal=prepare(root,run,cfg)
            except Exception as e:
                atomic(gate,{'status':'BLOCKED_DATA','error':repr(e),'utc':utc()});raise
        if old.pause(run):raise old.Paused()
        old.state(run,'THEORY_NUMERICAL_GATE');subprocess.run([sys.executable,'-m','unittest','discover','-s',str(root/'tests'),'-v'],cwd=root,check=True);finite_trade(run)
        # Prior proof draft bundled; no independent human proof/novelty gate claimed.
        atomic(run/'THEORY_GATE.json',{'status':'NUMERICAL_TESTS_PASS','human_proof_review':'PENDING','bibliographic_priority':'PENDING','scope':'T2/T3 implementation and toy finite type LP; no formal machine interval proof'})
        beta=cal['beta_scenario_proxy'];a,m,s,o=plans(cfg,beta);stages={'screen_algorithm':a,'screen_mechanism':m,'sensitivity':s,'oracle':o};
        for name,p in stages.items():frozen(run,'PLAN_'+name+'.json',p)
        pp=pilot_plan(cfg,beta,a,m,s,o);frozen(run,'PILOT_PLAN.json',pp)
        provisional_cp,provisional_cm=confirm_plan(cfg,beta,'dense_bound');atomic(run/'PLAN_COUNTS.json',{'status':'PROVISIONAL_BEFORE_LOCK','cases':sum(map(len,stages.values()))+len(provisional_cp)+len(provisional_cm),'by_stage':{**{k:len(v) for k,v in stages.items()},'confirm':len(provisional_cp),'confirm_mechanism':len(provisional_cm)},'reproduction':cfg['reproduction_count'],'pilot':len(pp)});old.state(run,'PILOT',cases=len(pp));old.run_cases(run,d0,pp,run/'pilot',min(4,cfg['workers']))
        cp,cm=confirm_plan(cfg,beta,'dense_bound');atomic(run/'PLAN_COUNTS.json',{'status':'PROVISIONAL_BEFORE_LOCK','cases':sum(map(len,stages.values()))+len(cp)+len(cm),'by_stage':{**{k:len(v) for k,v in stages.items()},'confirm':len(cp),'confirm_mechanism':len(cm)},'reproduction':cfg['reproduction_count'],'pilot':len(pp)});estimate(run,pp,{**stages,'confirm_proxy_for_estimate':cp,'confirm_mechanism':cm},cfg)
        old.state(run,'REPRODUCE_V5');reproduce(root,run,d0,cfg)
        for name,p in stages.items():
            if old.pause(run):raise old.Paused()
            old.state(run,name.upper(),cases=len(p));old.run_cases(run,d0,p,run/name,cfg['workers'])
        old.state(run,'LOCK');lock=choose(run,a,beta);lock.update({'source_gate_sha256':sha(gate),'manifest_sha256':sha(root/'MANIFEST.sha256'),'confirm_seeds':cfg['confirm_seeds'],'holdout_dates':cfg['holdout_dates'],'primary_quality_margin':.95,'primary_cpu_ratio':.8,'alpha_each':.0125,'mechanism_track':'fixed Nash vs block-robust; secondary descriptive','calibration_beta':beta});frozen(run,'LOCK.json',lock)
        cp,cm=confirm_plan(cfg,beta,lock['selected']);stages.update(confirm=cp,confirm_mechanism=cm)
        for name,p in [('confirm',cp),('confirm_mechanism',cm)]:frozen(run,'PLAN_'+name+'.json',p)
        atomic(run/'PLAN_COUNTS.json',{'cases':sum(map(len,stages.values())),'method_results':sum(len(c['methods'])+(2 if c['branch']=='oracle' else 0) for p in stages.values() for c in p),'by_stage':{k:len(v) for k,v in stages.items()},'reproduction':cfg['reproduction_count'],'pilot':len(pp)})
        for name,p in [('confirm',cp),('confirm_mechanism',cm)]:
            if old.pause(run):raise old.Paused()
            old.state(run,name.upper(),cases=len(p));old.run_cases(run,d1,p,run/name,cfg['workers'])
        old.state(run,'VERIFY');replay(run,stages,d0,d1,cfg)
        if old.pause(run):raise old.Paused()
        old.state(run,'STATISTICS');stats=statistics(run,stages,lock['selected'],cfg)
        atomic(run/'FINAL_GATE.json',{'status':'ENGINEERING_PASS_CORE','primary_joint_target_met':stats['joint_target_met'],'scientific_audit':'PENDING','publication_ready':False,'full_theory_protocol_implemented':False,'limitations':['EBA/BIS source audit only','No independent proof/priority audit','No equal actual CPU stopping experiment','No network marginal reconstruction or full historical stress calibration','No posted/audited multi-agent mechanism or proof of IC']})
        old.state(run,'PACKAGING');atomic(run/'RESULT_STATUS.json',{'stage':'COMPUTATION_AND_VERIFICATION_COMPLETE_CORE','results_verified':True,'scientific_audit':'PENDING','archive_state':'Packaging follows; outer receipt proves ZIP integrity.'});full=archive(root,run,True)
        try:lite=archive(root,run,False)
        except Exception as e:lite={'status':'LITE_FAILED_FULL_PRESERVED','error':repr(e)};print('LITE_FAILED',repr(e),flush=True)
        atomic(run/'ARCHIVE_REPORT.json',{'full':full,'lite':lite});old.state(run,'COMPLETE_CORE',results_verified=True,scientific_audit='PENDING',full=full,lite=lite);return 0
    except old.Paused:old.state(run,'PAUSED',resume_supported=True);return 75
    except Exception as e:
        trace=traceback.format_exc();(run/'ERROR.log').write_text(trace);print(trace,flush=True);prior=load(run/'STATUS.json').get('stage');old.state(run,'BLOCKED_DATA' if prior=='DATA_GATE' else 'FAILED',failed_stage=prior,error=repr(e),results_verified=False);return 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',required=True);a=p.parse_args();sys.exit(main(Path(a.root).resolve(),Path(a.run).resolve()))
