"""Crash-resumable orchestration. Stages are fail closed, outcomes never gate scientific success."""
import argparse,concurrent.futures as cf,collections,contextlib,csv,datetime,hashlib,json,math,os,platform,random,shutil,subprocess,sys,time,traceback,zipfile
from pathlib import Path
from .util import atomic,load,sha,utc,seed,require
from .data import prepare
from .plan import make_plan,group_rows,pilot_plan,case
from .model import solve
from .stats import report
G=None

def init(rows):
    global G;G=group_rows(rows)
def job(c,folder):
    p=Path(folder)/(c['id']+'.json');r=p.with_suffix('.receipt.json');t0=time.perf_counter()
    if p.is_file() and r.is_file():
        x=load(r);require(x['sha256']==sha(p) and x['case']==c,'Case receipt mismatch '+c['id']);return c['id'],x['wall_seconds'],True
    o=solve(G[(c['region'],c['date'])],c);atomic(p,o);elapsed=time.perf_counter()-t0;atomic(r,{'case':c,'sha256':sha(p),'wall_seconds':elapsed,'utc':utc()});return c['id'],elapsed,False

def state(run,stage,**kw):
    x={'stage':stage,'utc':utc(),'pid':os.getpid(),**kw};atomic(run/'STATUS.json',x);print('STAGE',stage,json.dumps(kw,ensure_ascii=False),flush=True)

def pause(run):return (run/'PAUSE_REQUESTED').exists()
class Paused(Exception):pass

def run_cases(run,rows,plan,folder,workers):
    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic();done=0;elapsed=0.;todo=[]
    for c in plan:
        p=folder/(c['id']+'.json');r=p.with_suffix('.receipt.json')
        if p.is_file() and r.is_file():
            v=load(r);require(v['case']==c and v['sha256']==sha(p),'Resume receipt mismatch '+c['id']);done+=1;elapsed+=v['wall_seconds']
        else:todo.append(c)
    initially_done=done;pending={};it=iter(todo);last=0.
    def progress(force=False):
        nonlocal last
        now=time.monotonic()
        if force or now-last>=20:
            rate=(done-initially_done)/max(now-start,1);eta=(len(plan)-done)/rate/3600 if rate>0 else None
            atomic(run/(folder.name.upper()+'_PROGRESS.json'),{'completed':done,'total':len(plan),'active':len(pending),'elapsed_this_session_seconds':now-start,'sum_case_wall_seconds':elapsed,'eta_hours_this_session_rate':eta,'utc':utc(),'pause_requested':pause(run)})
            print('PROGRESS',folder.name,done,'/',len(plan),'active',len(pending),'eta_hours',eta,flush=True);last=now
    if not todo:progress(True);return
    # Only one case per worker queued; pause does not start additional cases.
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(rows,)) as pool:
        def submit():
            if pause(run):return
            try:c=next(it)
            except StopIteration:return
            f=pool.submit(job,c,str(folder));pending[f]=c
        for _ in range(workers):submit()
        progress(True)
        while pending:
            completed,_=cf.wait(pending,timeout=15,return_when=cf.FIRST_COMPLETED)
            for f in completed:
                c=pending.pop(f)
                try:_,sec,_=f.result()
                except Exception as e:
                    atomic(run/'FAILED_CASE.json',{'case':c,'error':repr(e),'utc':utc()});raise
                done+=1;elapsed+=sec;submit()
            progress()
        progress(True)
    if done<len(plan):raise Paused()

def plan_binding(root,run,rows,cfg):
    binding={'manifest_sha256':sha(root/'MANIFEST.sha256'),'config_sha256':sha(root/'config.json'),'panel_sha256':sha(run/'data'/'PANEL.json'),'python':platform.python_version(),'numpy':__import__('numpy').__version__,'scipy':__import__('scipy').__version__,'platform':platform.platform(),'machine':platform.machine()}
    p=run/'RUN_BINDING.json'
    if p.exists():require(load(p)==binding,'Code/config/data/environment changed; use a new version, not resume')
    else:atomic(p,binding)
    design=make_plan(rows,cfg);pp=run/'PLAN.json'
    if pp.exists():require(load(pp)==design,'Frozen plan changed')
    else:atomic(pp,design)
    counts=collections.Counter((x['branch'],x['region'],x['n']) for x in design)
    atomic(run/'PLAN_COUNTS.json',{'cases':len(design),'method_results':sum(len(c['methods'])+(2 if c['branch']=='oracle' else 4 if c['branch']=='strategic' else 0) for c in design),'by_branch_region_n':[{'branch':b,'region':r,'n':n,'cases':v} for (b,r,n),v in sorted(counts.items())],'plan_sha256':sha(pp),'binding':binding});return design

def preflight(root,run,cfg):
    require(sys.version_info[:2]==(3,12),'Ubuntu 24.04 Python 3.12 required')
    require(shutil.disk_usage(run).free>=cfg['min_free_gib']*1024**3,'Insufficient free disk')
    require(1<=cfg['workers']<=max(1,len(os.sched_getaffinity(0))),'Configured worker count exceeds CPU affinity')
    subprocess.run([sys.executable,str(root/'scripts'/'verify_bundle.py'),str(root)],check=True)
    fr=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True);(run/'ENVIRONMENT.txt').write_text(fr)
    require(__import__('numpy').__version__=='2.2.6' and __import__('scipy').__version__=='1.15.3','Dependency pin mismatch')
    atomic(run/'PREFLIGHT.json',{'status':'PASS','utc':utc(),'workers':cfg['workers'],'cpu_affinity':len(os.sched_getaffinity(0)),'disk_free':shutil.disk_usage(run).free,'environment':fr,'gpu_required':False})

def estimate(run,plan,pilot,cfg):
    # Conservative measured wall/call proxy; exact partition and strategic classes special-cased.
    measured=[];by_n={};special={}
    for c in pilot:
        r=load(run/'pilot'/(c['id']+'.json'));receipt=load(run/'pilot'/(c['id']+'.receipt.json'));calls=sum(x['search_calls'] for x in r['results']);v={'id':c['id'],'n':c['n'],'branch':c.get('pilot_class','core'),'budget':c['budget'],'wall_seconds':receipt['wall_seconds'],'calls':calls,'methods':len(r['results'])};measured.append(v)
        if v['branch']=='core':by_n[c['n']]=v
        else:special[v['branch']]=v
    totals=0.;bybranch=collections.defaultdict(float)
    for c in plan:
        key=min(by_n,key=lambda n:abs(math.log(n/c['n'])));v=by_n[key];calls=max(1,c['budget']*(len(c['methods'])-1));per=max(v['wall_seconds']/max(v['calls'],1),.0001);scale=max(.5,c['n']/key)**1.0;sec=max(.05,v['wall_seconds']*.1)+calls*per*scale
        if c['branch']=='oracle' and 'oracle' in special:
            a=special['oracle'];sec=max(sec,a['wall_seconds']*(.15 if c['n']==6 else 1.0))
        if c['branch']=='strategic':sec*=2.0
        totals+=sec;bybranch[c['branch']]+=sec
    hours=totals/cfg['workers']/3600;atomic(run/'RUNTIME_ESTIMATE.json',{'pilot':measured,'nominal_hours':hours,'broad_range_hours':[hours*.35,hours*3.0],'by_branch_nominal_hours':{k:v/cfg['workers']/3600 for k,v in bybranch.items()},'workers':cfg['workers'],'method':'Measured actual case time divided by observed search calls; extrapolated to full allowed budget and sizes; not guaranteed. No outcome-based pruning.','long_run_warning':hours>cfg['max_estimated_wall_hours']});print('ESTIMATED_NOMINAL_HOURS',hours,flush=True)

def replay_job(c,runpath):
    import numpy as np
    from .model import Problem
    run=Path(runpath);p=run/'cases'/(c['id']+'.json');r=run/'replay'/(c['id']+'.json');sourcehash=sha(p)
    if r.is_file():
        x=load(r);require(x['case_sha256']==sourcehash and x['status']=='PASS','Replay receipt mismatch');return c['id']
    rows=G[(c['region'],c['date'])];old=load(p);new=solve(rows,c);maxerr=0.
    require(old['bank_ids']==new['bank_ids'],'Replay bank sample mismatch');o={x['method']:x for x in old['results']};n={x['method']:x for x in new['results']};require(set(o)==set(n),'Replay methods mismatch')
    for name,a in o.items():
        b=n[name];require(a['groups']==b['groups'] and a['search_calls']==b['search_calls'],'Replay partition/call mismatch '+c['id']+' '+name)
        for k in ('loss_vector','objective_vector','mean_utility','comp','train_objective'):
            err=float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k]))));maxerr=max(err,maxerr);require(err<=1e-8,'Replay numerical mismatch '+c['id']+' '+name+' '+k)
    # Independently re-evaluate STORED partitions with dense matrix arithmetic for n<=10.
    # This avoids declaring equivalent tie-breaking partitions inconsistent.
    if c['n']<=10:
        q=Problem(rows,c,c['train'],c['test'],reference=True)
        for name,a in o.items():
            pp=q
            if name.startswith('adaptive_misreport_'):
                mis=float(name.rsplit('_',1)[1]);pp=Problem(rows,c,c['train'],c['test'],reference=True);pp.obs_train[:,pp.target]*=1+mis;pp.obs_test[:,pp.target]*=1+mis;pp.trainbase=pp.base(pp.obs_train);pp.testobsbase=pp.base(pp.obs_test)
            gs=[tuple(g) for g in a['groups']];ref=pp.finish(gs,np.asarray(a['comp']))
            for k in ('loss_vector','objective_vector','mean_utility'):
                err=float(np.max(np.abs(np.asarray(a[k])-np.asarray(ref[k]))));maxerr=max(err,maxerr);require(err<=1e-8,'Dense reference mismatch '+c['id']+' '+name+' '+k)
            require(abs(pp.train_eval(gs)['objective']-a['train_objective'])<=1e-8,'Dense train objective mismatch')
    atomic(r,{'status':'PASS','case_sha256':sourcehash,'max_abs_error':maxerr,'mode':'deterministic_replay_plus_dense_reference' if c['n']<=10 else 'deterministic_sparse_replay','utc':utc()});return c['id']

def replay(run,rows,plan,cfg):
    selected=sorted(plan,key=lambda c:seed('replay',c['id']))[:max(cfg['replay_min_cases'],math.ceil(len(plan)*cfg['replay_fraction']))];selected=selected[:len(plan)]
    extras={}
    for c in sorted(plan,key=lambda c:seed('replay_extra',c['id'])):
        k=(c['branch'],c['region'],c['n'])
        if k not in extras:extras[k]=c
    selected=list({c['id']:c for c in selected+list(extras.values())}.values());selected.sort(key=lambda c:c['id']);atomic(run/'REPLAY_PLAN.json',[c['id'] for c in selected]);rd=run/'replay';rd.mkdir(exist_ok=True)
    checked=0;todo=[]
    for c in selected:
        r=rd/(c['id']+'.json')
        if r.is_file():
            x=load(r);require(x['case_sha256']==sha(run/'cases'/(c['id']+'.json')) and x['status']=='PASS','Replay receipt mismatch');checked+=1
        else:todo.append(c)
    it=iter(todo);pending={};workers=min(cfg['workers'],8)
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(rows,)) as pool:
        def submit():
            if pause(run):return
            try:c=next(it)
            except StopIteration:return
            pending[pool.submit(replay_job,c,str(run))]=c
        for _ in range(workers):submit()
        while pending:
            finished,_=cf.wait(pending,timeout=20,return_when=cf.FIRST_COMPLETED)
            for f in finished:
                pending.pop(f);f.result();checked+=1;submit()
            atomic(run/'REPLAY_PROGRESS.json',{'completed':checked,'total':len(selected),'active':len(pending),'utc':utc()});print('REPLAY',checked,'/',len(selected),flush=True)
    if checked<len(selected):raise Paused()
    atomic(run/'REPLAY_REPORT.json',{'status':'PASS','checked':checked,'planned':len(selected),'dense_reference_n_le_10':sum(c['n']<=10 for c in selected),'scope':'Deterministic rerun of sampled full cases; independent dense clearing re-evaluates saved small partitions. Not independent human audit.'})

def verify_results(run,plan):
    expected={c['id'] for c in plan};actual={p.stem for p in (run/'cases').glob('*.json') if not p.name.endswith('.receipt.json')};require(expected==actual,'Case completeness mismatch')
    entries=[]
    for c in plan:
        p=run/'cases'/(c['id']+'.json');r=load(p.with_suffix('.receipt.json'));require(r['case']==c and r['sha256']==sha(p),'Case integrity mismatch')
        o=load(p);require(o['case']==c,'Case binding mismatch');methods=set(c['methods']);methods.update(['exact_ir','exact_relaxed'] if c['branch']=='oracle' else [f'adaptive_misreport_{x:+.1f}' for x in (-.5,-.2,.2,.5)] if c['branch']=='strategic' else []);require({x['method'] for x in o['results']}==methods and len(o['results'])==len(methods),'Method completeness mismatch');entries.append({'id':c['id'],'sha256':r['sha256'],'methods':len(methods)})
    atomic(run/'CASE_MANIFEST.json',entries);atomic(run/'VERIFICATION.json',{'status':'PASS','cases':len(entries),'method_results':sum(x['methods'] for x in entries),'sha256':sha(run/'CASE_MANIFEST.json')})

def archive(root,run,full):
    dest=root/'results';dest.mkdir(exist_ok=True);kind='RESULTS' if full else 'AUDIT_LITE';p=dest/f'{run.name}_{kind}.zip';temp=p.with_suffix('.tmp')
    # Never include mutable runtime, venv or previous runs. Include original package code and manifests.
    base=[]
    for line in (root/'MANIFEST.sha256').read_text().splitlines():
        _,rel=line.split('  ',1);base.append(('project/'+rel,root/rel))
    base.append(('project/MANIFEST.sha256',root/'MANIFEST.sha256'))
    runfiles=[('run/'+str(x.relative_to(run)),x) for x in sorted(run.rglob('*')) if x.is_file() and not x.name.endswith('.tmp') and x.name not in {'PAUSE_REQUESTED','run.lock'}]
    if full: chosen=base+runfiles
    else:
        # Prioritize source bytes, complete metrics, plans, verification and deterministic sampled cases.
        mandatory=[x for x in runfiles if not x[0].startswith(('run/cases/','run/pilot/','run/replay/'))];chosen=base+mandatory
        used=sum(x.stat().st_size+512 for _,x in chosen);require(used<400_000_000,'Mandatory audit files exceed compact budget; full archive retained')
        bycase=collections.defaultdict(list)
        for name,x in runfiles:
            if name.startswith(('run/cases/','run/pilot/','run/replay/')):bycase[(name.split('/')[1],x.name.split('.')[0])].append((name,x))
        strata=collections.defaultdict(list)
        for k,entries in bycase.items():
            # Include all pilot and replay receipts first. Cases stratified by branch/region/size.
            if k[0]!='cases':stratum=(k[0],)
            else:
                c=load(next(x for _,x in entries if not x.name.endswith('.receipt.json')))['case'];stratum=('cases',c['branch'],c['region'],c['n'])
            strata[stratum].append(k)
        for k,vals in strata.items():vals.sort(key=lambda a:seed('lite',a))
        included=0
        while any(strata.values()) and included<500:
            for k in sorted(strata,key=str):
                if not strata[k]:continue
                g=strata[k].pop();ents=bycase[g];cost=sum(x.stat().st_size+512 for _,x in ents)
                if used+cost<420_000_000:chosen.extend(ents);used+=cost;included+=1
                if included>=500:break
    manifest=[]
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for name,x in chosen:
            z.write(x,name);manifest.append({'path':name,'sha256':sha(x),'bytes':x.stat().st_size})
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps({'scope':kind,'files':manifest,'raw_case_sampling':not full,'case_files_included':sum(n.startswith('run/cases/') and not n.endswith('.receipt.json') for n,_ in chosen)},indent=2))
    with zipfile.ZipFile(temp) as z:
        for m in manifest:
            with z.open(m['path']) as f:require(hashlib.file_digest(f,'sha256').hexdigest()==m['sha256'],'Archive member hash mismatch '+m['path'])
        require(json.loads(z.read('ARCHIVE_MANIFEST.json'))['files']==manifest,'Archive manifest mismatch')
    if not full:require(temp.stat().st_size<500_000_000,'Audit ZIP exceeds upload ceiling')
    os.replace(temp,p);receipt={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'kind':kind,'complete':True};atomic(p.with_suffix('.zip.receipt.json'),receipt);print('RESULT_ARCHIVE',json.dumps(receipt),flush=True);return receipt

def main(root,run):
    cfg=load(root/'config.json');run.mkdir(parents=True,exist_ok=True)
    try:
        state(run,'PREFLIGHT');preflight(root,run,cfg)
        if pause(run):raise Paused()
        state(run,'DATA_GATE');rows=prepare(root,run,cfg)
        if pause(run):raise Paused()
        state(run,'UNIT_TESTS');subprocess.run([sys.executable,'-m','unittest','discover','-s',str(root/'tests'),'-v'],cwd=root,check=True)
        design=plan_binding(root,run,rows,cfg);print('PLAN_CASES',len(design),flush=True)
        pp=pilot_plan(rows,cfg,design);atomic(run/'PILOT_PLAN.json',pp)
        state(run,'PILOT',cases=len(pp));run_cases(run,rows,pp,run/'pilot',min(cfg['workers'],4));estimate(run,design,pp,cfg)
        if pause(run):raise Paused()
        atomic(run/'FULL_ADMISSION.json',{'status':'PASS','data_gate_sha256':sha(run/'data'/'DATA_GATE.json'),'plan_sha256':sha(run/'PLAN.json'),'pilot_completed':len(pp),'utc':utc(),'scientific_success_required':False})
        state(run,'FULL',cases=len(design));run_cases(run,rows,design,run/'cases',cfg['workers'])
        if pause(run):raise Paused()
        state(run,'VERIFY');verify_results(run,design);replay(run,rows,design,cfg)
        if pause(run):raise Paused()
        state(run,'STATISTICS');report(run,design,cfg)
        state(run,'PACKAGING');atomic(run/'RESULT_STATUS.json',{'stage':'COMPUTATION_AND_VERIFICATION_COMPLETE','results_verified':True,'archive_state':'Packaging follows; outer receipt proves ZIP integrity.'});atomic(run/'FINAL_GATE.json',{'status':'ENGINEERING_PASS','scientific_audit':'PENDING','publication_ready':False,'data_gate':'PASS','case_verification':'PASS','replay':'PASS','statistics':'COMPLETE','utc':utc()})
        full=archive(root,run,True)
        try:lite=archive(root,run,False)
        except Exception as e:lite={'status':'LITE_FAILED_FULL_PRESERVED','error':repr(e)};print('LITE_ERROR',repr(e),flush=True)
        atomic(run/'ARCHIVE_REPORT.json',{'full':full,'lite':lite});state(run,'COMPLETE',results_verified=True,scientific_audit='PENDING',full=full,lite=lite)
        return 0
    except Paused:
        state(run,'PAUSED',resume_supported=True);return 75
    except Exception as e:
        trace=traceback.format_exc();(run/'ERROR.log').write_text(trace);print(trace,flush=True);previous=load(run/'STATUS.json').get('stage');state(run,'BLOCKED_DATA' if previous=='DATA_GATE' else 'FAILED',failed_stage=previous,error=repr(e),results_verified=False);return 1

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--run',required=True);a=ap.parse_args();sys.exit(main(Path(a.root).resolve(),Path(a.run).resolve()))
