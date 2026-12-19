"""Trace report-only selection and verified-cap contingent execution.
Verification is an assumed observation by an execution agent, not implemented sensing.
"""
import argparse,json,copy,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from rabita.model import Problem
from rabita.plan import case,group_rows
from .compare import run_search

def movement_record(p,g,actual,report,incoming):
    ix,delta,cost,moved=p.movement(g,actual,report,incoming)
    available=report[:,ix]+incoming[:,ix]-p.b[ix]
    donor=np.minimum(np.maximum(available,0),p.case['transfer_cap']*actual[:,ix]/(1+p.case['fee']))
    need=np.maximum(-available,0);total=donor.sum(axis=1)
    sent=donor*np.divide(moved,total,out=np.zeros_like(total),where=total>0)[:,None]
    assert np.all((1+p.case['fee'])*sent<=p.case['transfer_cap']*actual[:,ix]+1e-14)
    assert np.all(actual[:,ix]+delta>=-1e-14)
    assert np.max(np.abs(delta.sum(axis=1)+cost))<=1e-12
    return {'group':list(g),'report':report[:,ix].tolist(),'actual':actual[:,ix].tolist(),'reported_baseline_incoming':incoming[:,ix].tolist(),'donor_capacity':donor.tolist(),'recipient_need':need.tolist(),'sent':sent.tolist(),'delta':delta.tolist(),'fee':cost.tolist(),'moved':moved.tolist()}

def example():
    p=Problem.__new__(Problem);p.n=3;p.reference=False;p.P=csr_matrix((3,3));p.b=np.ones(3);p.den=3.;p.ext=np.ones(3);p.eq=np.ones(3)*10
    p.case={'fee':.1,'transfer_cap':.6,'comp_cap':1.,'distress':2.,'settlement':'nash','cap':3};p.obs_train=np.array([[3.,2.,0.]]);p.train=np.array([[.1,1.2,0.]])
    p.trainbase=p.base(p.obs_train);g=[(0,1,2)];pred=p.evaluate(g,p.obs_train,p.obs_train,p.trainbase,p.trainbase)
    actual=p.evaluate(g,p.train,p.obs_train,p.trainbase,p.base(p.train),pred['comp'],False)
    planned=movement_record(p,g[0],p.obs_train,p.obs_train,p.trainbase['incoming']);executed=movement_record(p,g[0],p.train,p.obs_train,p.trainbase['incoming'])
    naive=p.train+np.array(planned['delta']);assert naive.min()<0
    return {'planned':planned,'executed':executed,'naive_fixed_amount_min_resource':float(naive.min()),'planned_objective':pred['objective'],'actual_objective':actual['objective'],'fixed_compensation':pred['comp'].tolist(),'note':'Frozen policy with recalculated proportional flows under observed execution caps; not frozen currency amounts.'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];spec=json.loads((root/'experiment/spec.json').read_text());assert hashlib.sha256(a.panel.read_bytes()).hexdigest()==spec['panel_sha256']
    a.out.mkdir(parents=True,exist_ok=False);cfg=json.loads((root/'config.json').read_text());rows=group_rows(json.loads(a.panel.read_text()))['US_FDIC','2008-12-31'];records=[]
    for noise in [0.,.15,.35]:
        for seed in range(8410000,8410004):
            c=case(dict(cfg,train_shocks=16,test_shocks=32),'r2_information','US_FDIC','2008-12-31',25,seed,{'noise':noise,'interbank':spec['interbank']},40,['warm']);p=Problem(rows,c,16,32)
            result=run_search(p,'warm',40);groups=[tuple(g) for g in result['groups']];comp=np.array(result['comp'])
            # Change hidden actual training resources only. Same reports must select same package.
            q=copy.copy(p);q.train=p.train*.5;q.true_train_base=q.base(q.train)
            other=run_search(q,'warm',40)
            assert result['groups']==other['groups'] and result['comp']==other['comp'] and result['train_objective']==other['train_objective']
            traces=[]
            for split in ['train','test']:
                actual=getattr(p,split);report=getattr(p,'obs_'+split);obsbase=p.trainbase if split=='train' else p.testobsbase
                for g in groups:
                    planned=movement_record(p,g,report,report,obsbase['incoming']);executed=movement_record(p,g,actual,report,obsbase['incoming']);traces.append({'split':split,'planned':planned,'executed':executed})
            held=p.finish(groups,comp);ids=sorted(i for g in groups for i in g)
            targets=sorted(set([p.target,int(np.argmax(p.a))]))
            records.append({'case':c,'bank_ids':[b['bank'] for b in p.banks],'groups':result['groups'],'fixed_compensation':result['comp'],'member_count':len(ids),'empty_partition':not bool(ids),'heldout_member_ir_fraction':held['member_ir_fraction'],'heldout_member_min_gain':held['member_min_gain'],'unique_strategy_targets':len(targets),'target_bank_ids':[p.banks[i]['bank'] for i in targets],'hidden_training_resources_invariance':True,'traces':traces})
    (a.out/'COUNTEREXAMPLE_AND_POLICY.json').write_text(json.dumps(example(),indent=2));(a.out/'INFORMATION_TRACES.json').write_text(json.dumps(records,indent=2))
    summary={'cases':len(records),'noise_counts':{str(k):sum(r['case']['noise']==k for r in records) for k in [0.,.15,.35]},'empty_partitions':sum(r['empty_partition'] for r in records),'unique_target_counts':{str(k):sum(r['unique_strategy_targets']==k for r in records) for k in [1,2]},'hidden_resources_invariance_checks':len(records),'movement_records':sum(2*len(r['traces']) for r in records),'claim':'Assumed execution-stage verification; report-based predicted IR only; no true/ex-post IR guarantee or implemented verifier'}
    (a.out/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
