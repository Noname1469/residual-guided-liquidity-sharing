"""Read-only resource/input check. Availability does not imply exclusive allocation."""
import argparse,json,os,platform,shutil,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def inspect(panel,output_parent):
    spec=json.loads((ROOT/'experiment/PILOT_SPEC.json').read_text());main=json.loads((ROOT/'experiment/spec.json').read_text());issues=[]
    if hashlib.sha256(panel.read_bytes()).hexdigest()!=main['panel_sha256']:issues.append('INPUT_HASH_MISMATCH')
    available=None;quota=None
    if platform.system()=='Linux':
        mem=dict((line.split(':')[0],int(line.split()[1])*1024) for line in Path('/proc/meminfo').read_text().splitlines() if len(line.split())>=2)
        available=mem.get('MemAvailable')
        cg=Path('/sys/fs/cgroup')
        if (cg/'memory.max').exists() and (cg/'memory.max').read_text().strip()!='max':available=min(available,int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text()))
        if (cg/'cpu.max').exists():
            x=(cg/'cpu.max').read_text().split();quota=None if x[0]=='max' else int(x[0])/int(x[1])
    elif platform.system()=='Windows':
        import ctypes
        class Memory(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in ['total','available','page_total','page_available','virtual_total','virtual_available','extended']]
        m=Memory();m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):available=m.available
    free=shutil.disk_usage(output_parent).free
    if available is None or available<spec['minimum_available_memory_gib']*2**30:issues.append('MEMORY_NOT_ADMITTED')
    if free<spec['minimum_free_disk_gib']*2**30:issues.append('DISK_NOT_ADMITTED')
    if quota is not None and quota<1:issues.append('CPU_QUOTA_BELOW_ONE')
    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    workloads=subprocess.run(['ps','-eo','pid,pcpu,pmem,comm','--sort=-pcpu'],capture_output=True,text=True).stdout.splitlines()[:16] if platform.system()=='Linux' else ['Inspect active workloads in Task Manager; not an exclusive timing environment.']
    return {'status':'PASS' if not issues else 'FAIL','issues':issues,'platform':platform.platform(),'available_memory_bytes':available,'free_disk_bytes':free,'cpu_quota':quota,'cpu_affinity':affinity,'load_average':os.getloadavg() if hasattr(os,'getloadavg') else None,'workload_snapshot':workloads,'exclusive_allocation_verified':False,'input_sha256':main['panel_sha256'],'limits':spec}
def main():
    a=argparse.ArgumentParser();a.add_argument('--panel',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args()
    report=inspect(v.panel,v.out.resolve().parent)
    with v.out.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2));raise SystemExit(0 if report['status']=='PASS' else 2)
if __name__=='__main__':main()
