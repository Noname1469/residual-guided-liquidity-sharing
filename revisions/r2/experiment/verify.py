"""Verify receipts and matched outcomes from recorded pilot results."""
import argparse,hashlib,json
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);a=ap.parse_args();d=a.run
    assert json.loads((d/'RUN_STATUS.json').read_text())['RUN_EXIT']==0
    assert 'RUN_EXIT=0' in (d/'run.log').read_text()
    files=list(d.glob('r2_pilot_*.json'));assert len(files)==120
    results=[]
    for p in files:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().strip()
        r=json.loads(p.read_text());assert not r['correctness_failures'];assert r['attempts']==r['pruned']+r['cleared'];results.append(r)
    cases=sorted(set(r['case']['id'] for r in results));assert len(cases)==6
    for c in cases:
        rs=[r for r in results if r['case']['id']==c];assert len(rs)==20
        base=next(r for r in rs if r['kind']=='diagnostic' and r['method']=='warm')
        for r in rs:
            assert r['groups']==base['groups'] and [x[:2] for x in r['trace']]==[x[:2] for x in base['trace']]
            assert max(abs(x-y) for x,y in zip(r['comp'],base['comp']))<=1e-8
            assert abs(r['train_objective']-base['train_objective'])<=1e-10
    print(json.dumps({'status':'PASS','files':len(files),'cases':len(cases),'verified_receipts':len(files),'science_verified':False},indent=2))
if __name__=='__main__':main()
