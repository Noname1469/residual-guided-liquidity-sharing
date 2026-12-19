"""Isolated diagnostic / four-period balanced timing runner. Never writes frozen data.
Usage: python -m experiment.run --mode smoke --out NEW_DIRECTORY
       python -m experiment.run --mode micro --panel FILE --out NEW_DIRECTORY
       python -m experiment.run --mode full --panel FILE --out NEW_DIRECTORY
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib,platform,sys,time,traceback,csv,math,itertools,signal
from pathlib import Path
import numpy as np
from .compare import run_search,METHODS
from rabita.model import Problem
from rabita.plan import case,group_rows

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def fixture(n=60):return [dict(region='US_FDIC',date='2025-06-30',bank=str(i),assets=100+i,liabilities=(100+i)*.9,cash=(100+i)*(.015+.30*(i%7)/6),equity=(100+i)*.1,source='SYNTHETIC_SMOKE_ONLY') for i in range(n)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','micro','pilot','full'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--panel',type=Path);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    def stopped(signum,frame):raise KeyboardInterrupt('Termination requested')
    signal.signal(signal.SIGTERM,stopped)
    spec=json.loads((ROOT/'experiment/spec.json').read_text());cfg=json.loads((ROOT/'config.json').read_text());out=a.out.resolve()
    if out==ROOT or ROOT in out.parents:raise ValueError('Output must be outside version root')
    if a.mode!='smoke' and not a.panel:raise ValueError('Verified panel required')
    panel_hash=sha(a.panel) if a.panel else None
    if a.mode!='smoke' and panel_hash!=spec['panel_sha256']:raise ValueError('Panel digest does not match protocol')
    provenance={'mode':a.mode,'spec_sha256':sha(ROOT/'experiment/spec.json'),'pilot_spec_sha256':sha(ROOT/'experiment/PILOT_SPEC.json'),'config_sha256':sha(ROOT/'config.json'),'panel_sha256':panel_hash,'sources':{str(p.relative_to(ROOT)):sha(p) for d in ('experiment','rabita') for p in (ROOT/d).glob('*.py')}}
    if a.resume:
        if not out.is_dir() or json.loads((out/'BINDING.json').read_text())!=provenance:raise ValueError('Resume binding mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False);write(out/'BINDING.json',provenance)
    log=(out/'run.log').open('a',encoding='utf-8')
    def event(s):print(s,flush=True);log.write(s+'\n');log.flush()
    try:
        import scipy
        from threadpoolctl import threadpool_info
        env={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'threadpools':threadpool_info(),'timer':'process_time; perf_counter','workers':1,'measured_start_epoch':time.time()}
        write(out/'ENVIRONMENT.json',env)
        if any(v.get('num_threads',1)>1 for v in env['threadpools']):raise RuntimeError('BLAS thread admission failed')
        rows=fixture() if a.mode=='smoke' else json.loads(a.panel.read_text());grouped=group_rows(rows)
        if a.mode=='smoke':contexts=[('2025-06-30',10,8200000,k) for k in (0.,.15)]
        elif a.mode=='micro':contexts=[(spec['development_dates'][0],25,8200100,k) for k in (0.,.15)]
        elif a.mode=='pilot':
            pilot=json.loads((ROOT/'experiment/PILOT_SPEC.json').read_text());contexts=[(pilot['date'],n,pilot['seed'],k) for n in pilot['sizes'] for k in pilot['noise_levels']]
        else:contexts=list(itertools.product(spec['development_dates'],spec['sizes'],spec['seeds'],spec['noise_levels']))
        records=[];diagnostic_count=0;run_start=time.perf_counter()
        for date,n,sd,noise in contexts:
            tr,te=(8,16) if a.mode=='smoke' else (16,32) if a.mode=='micro' else (128,1024)
            budget=24 if a.mode=='smoke' else 40 if a.mode=='micro' else 4*n
            if a.mode=='pilot':tr,te=pilot['train_shocks'],pilot['test_shocks'];budget=pilot['attempt_budget_by_size'][str(n)]
            c=case(dict(cfg,train_shocks=tr,test_shocks=te),'r2_'+a.mode,'US_FDIC',date,n,sd,{'noise':noise,'interbank':spec['interbank']},budget,list(METHODS))
            if ('US_FDIC',date) not in grouped:raise ValueError('Missing date '+date)
            selected=grouped['US_FDIC',date];p=Problem(selected,c,tr,te)
            jobs=[('diagnostic',0,list(METHODS))]+[('timing',i,list(METHODS)[i:]+list(METHODS)[:i]) for i in range(4)]
            reference=None
            for kind,rep,order in jobs:
                for method in order:
                    key=f'{c["id"]}_{kind}_{rep}_{method}';path=out/(key+'.json');receipt=out/(key+'.sha256')
                    if a.resume and path.exists() and receipt.exists():
                        if sha(path)!=receipt.read_text().strip():raise ValueError('Corrupt resume artifact')
                        result=json.loads(path.read_text())
                    else:
                        result=run_search(p,method,budget,spec['lower_steps'],diagnostics=kind=='diagnostic',shadow=kind=='diagnostic')
                        result.update(case=c,kind=kind,repetition=rep,execution_order=order,bank_ids=[x['bank'] for x in p.banks]);write(path,result);receipt.write_text(sha(path)+'\n')
                    if kind=='diagnostic':diagnostic_count+=1
                    if reference is None:reference=result
                    matched=(result['groups']==reference['groups'] and result['pool_sha256']==reference['pool_sha256'] and [x[:2] for x in result['trace']]==[x[:2] for x in reference['trace']] and all(abs(x[2]-y[2])<=1e-10 for x,y in zip(result['trace'],reference['trace'])) and np.max(np.abs(np.array(result['comp'])-reference['comp']))<=1e-8 and abs(result['train_objective']-reference['train_objective'])<=1e-10 and abs(result['heldout_objective']-reference['heldout_objective'])<=1e-10)
                    if result['correctness_failures'] or not matched:raise RuntimeError('Correctness mismatch retained: '+key)
                    if kind=='timing':records.append({'case':c['id'],'n':n,'noise':noise,'seed':sd,'date':date,'method':method,'repetition':rep,'cpu':result['search_cpu'],'wall':result['search_wall'],'pruned':result['pruned'],'cleared':result['cleared']})
                event(f'{c["id"]} {kind} repetition={rep} PASS')
        with (out/'TIMING_ROWS.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        # Collapse repeats within case; dates remain within seed blocks. Descriptive only.
        by={}
        for r in records:by.setdefault((r['case'],r['method']),[]).append(r['cpu'])
        summary=[]
        for n in sorted({r['n'] for r in records}):
            for noise in sorted({r['noise'] for r in records}):
                cases={r['case'] for r in records if r['n']==n and r['noise']==noise}
                seed_for={r['case']:r['seed'] for r in records}
                for method,reference_method in [('transfer','warm'),('capped','warm'),('residual','warm'),('residual','transfer'),('residual','capped')]:
                    if any(np.mean(by[c,m])<=0 for c in cases for m in (method,reference_method)):
                        summary.append({'n':n,'noise':noise,'method':method,'reference':reference_method,'cases':len(cases),'descriptive_geometric_cpu_ratio':None,'interval_status':'NOT_ESTIMABLE_CPU_TIMER_RESOLUTION; no cases dropped'})
                        continue
                    blocks={}
                    for c in sorted(cases):
                        blocks.setdefault(seed_for[c],[]).append(math.log(np.mean(by[c,method])/np.mean(by[c,reference_method])))
                    values=np.array([np.mean(blocks[s]) for s in sorted(blocks)])
                    interval=None
                    if len(values)>=2:
                        rng=np.random.default_rng(20261203)
                        draws=np.exp(rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1))
                        interval=np.quantile(draws,[.025,.975]).tolist()
                    summary.append({'n':n,'noise':noise,'method':method,'reference':reference_method,'cases':len(cases),'seed_blocks':len(values),'descriptive_geometric_cpu_ratio':float(np.exp(values.mean())),'descriptive_seed_block_95pct_interval':interval,'interval_status':'DESCRIPTIVE_ONLY' if interval else 'NOT_ESTIMABLE_ONE_SEED'})
        write(out/'SUMMARY.json',{'scope':'SMOKE_ONLY' if a.mode=='smoke' else 'REAL_DATA_MICRO_NOT_INFERENCE' if a.mode=='micro' else 'BOUNDED_PILOT_NOT_INFERENCE' if a.mode=='pilot' else 'NEW_DEVELOPMENT_COMPARISON_NOT_OLD_CONFIRMATION','diagnostic_evaluations':diagnostic_count,'timing_rows':len(records),'ratios':summary,'elapsed_wall':time.perf_counter()-run_start,'decision_matches':True,'interval_protocol':'10000 percentile resamples of seed means; dates fixed; seed=20261203; no confirmatory inference'})
        write(out/'RUN_STATUS.json',{'status':'COMPLETE','RUN_EXIT':0,'scientific_ready':False});event('RUN_EXIT=0')
    except BaseException as e:
        write(out/'RUN_STATUS.json',{'status':'STOPPED' if isinstance(e,KeyboardInterrupt) else 'FAILED','RUN_EXIT':1,'error':str(e)});event(traceback.format_exc());event('RUN_EXIT=1');raise
    finally:log.close()
if __name__=='__main__':main()
