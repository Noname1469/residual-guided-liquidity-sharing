"""Bound only this newly-created child; never stop another project or tmux session."""
import argparse,json,os,signal,subprocess,sys,time,hashlib
from pathlib import Path
from .preflight import inspect,ROOT
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--allocation-confirmed',action='store_true');ap.add_argument('--local-check',action='store_true');a=ap.parse_args()
    if not a.local_check and (sys.platform!='linux' or not a.allocation_confirmed):raise ValueError('Linux server pilot requires confirmed one-core/4 GiB allocation')
    out=a.out.resolve()
    if out==ROOT or ROOT in out.parents:raise ValueError('Output must be outside source tree')
    spec=json.loads((ROOT/'experiment/PILOT_SPEC.json').read_text());report=inspect(a.panel,out.parent)
    if report['status']!='PASS':print(json.dumps(report,indent=2));raise SystemExit(2)
    if a.resume:
        if not out.is_dir():raise ValueError('Resume directory missing')
    else:out.mkdir(exist_ok=False)
    stamp=time.time_ns();(out/f'PREFLIGHT_{stamp}.json').write_text(json.dumps(report,indent=2))
    def limits():
        import resource
        os.setsid();resource.setrlimit(resource.RLIMIT_AS,(spec['address_space_gib']*2**30,)*2)
        resource.setrlimit(resource.RLIMIT_CPU,(spec['wall_limit_seconds'],spec['wall_limit_seconds']+5))
        if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cmd=[sys.executable,'-u','-m','experiment.run','--mode','pilot','--panel',str(a.panel.resolve()),'--out',str(out/'run')]
    if a.resume:cmd+=['--resume']
    with (out/f'LAUNCH_{stamp}.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits if sys.platform=='linux' else None)
        (out/'CHILD_PROCESS.json').write_text(json.dumps({'pid':child.pid,'new_process_group':sys.platform=='linux','owner':'this launch only','start_ns':stamp}))
        start=time.monotonic();state='COMPLETE'
        try:exitcode=child.wait(timeout=spec['wall_limit_seconds'])
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            state='STOPPED'
            if sys.platform=='linux':os.killpg(child.pid,signal.SIGTERM)
            else:child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            exitcode=1
        if exitcode!=0 and state=='COMPLETE':state='FAILED'
        result={'status':state,'RUN_EXIT':exitcode,'wall_seconds':time.monotonic()-start,'location':'LOCAL_CHECK' if a.local_check else 'SERVER','address_space_limit_enforced':sys.platform=='linux','server_execution_claim':not a.local_check,'scientific_ready':False}
        (out/'PILOT_STATUS.json').write_text(json.dumps(result,indent=2));log.write('\nRUN_EXIT='+str(exitcode)+'\n')
    print(json.dumps(result,indent=2));raise SystemExit(exitcode)
if __name__=='__main__':main()
