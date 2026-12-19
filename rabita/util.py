import hashlib,json,os,time,datetime
from pathlib import Path

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8');os.replace(t,p)
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def seed(*args): return int.from_bytes(hashlib.sha256(json.dumps(args,sort_keys=True).encode()).digest()[:8],'little')
def require(c,msg):
    if not c: raise RuntimeError(msg)
