import json,tempfile,unittest,copy,math,csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from rabita.model import clearing,Problem,solve,partitions,search
from rabita.plan import case,make_plan,pilot_plan,group_rows
from rabita.data import validate_record,map_columns,date,fdic,prepare
from rabita.util import sha,atomic
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config.json').read_text())

def fixture(n=60,region='US_FDIC',dt='2025-06-30'):
    return [dict(region=region,date=dt,bank=str(i),assets=100+i,liabilities=(100+i)*.9,cash=(100+i)*(.015+.30*(i%7)/6),equity=(100+i)*.1,source='TEST_FIXTURE_NOT_EMPIRICAL') for i in range(n)]

def make_fdic_fixture(root, n=12, dt='2025-06-30', wrong_date=False, duplicate=False):
    src=root/'inputs'/'fdic';src.mkdir(parents=True,exist_ok=True);name=dt.replace('-','')+'.csv';p=src/name
    with p.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['CERT','REPDTE','ASSET','LIAB','CHBAL','EQ'])
        for i in range(n):
            a=100+i;w.writerow([1 if duplicate and i==1 else i+1, '20250331' if wrong_date and i==0 else dt.replace('-',''),a,a*.9,a*(.015+.30*(i%7)/6),a*.1])
    atomic(src/'SOURCE_MANIFEST.json',{'mode':'frozen_uploaded_csv','dates':{dt:{'file':name,'uploaded_filename':'TEST_FIXTURE_NOT_EMPIRICAL.csv','sha256':sha(p),'bytes':p.stat().st_size,'reported':n,'valid':n,'excluded':{}}}})
    return p

class Core(unittest.TestCase):
    def cfg(self):return dict(CFG,train_shocks=12,test_shocks=24,oracle_train_shocks=12,oracle_test_shocks=24)
    def test_clearing_fixed_point(self):
        P=csr_matrix([[0.,.2],[.2,0.]]);b=np.array([1.,1.]);e=np.array([[.4,1.],[0,0]])
        a=clearing(P,b,e);d=clearing(P,b,e,True)
        self.assertTrue(np.allclose(a[0],d[0]));self.assertTrue(np.allclose(a[0][0],[.6,1.]));self.assertTrue(np.allclose(a[0][1],[0.,0.],atol=1e-9))
    def test_partition_counts(self):
        self.assertEqual(len(list(partitions(tuple(range(4)),4))),15);self.assertEqual(len(list(partitions(tuple(range(6)),6))),203)
    def test_oracle_and_conservation(self):
        cfg=self.cfg();c=case(cfg,'oracle','US_FDIC','2025-06-30',6,1,{'due':.2,'severity':.08},30);rows=fixture()
        a=solve(rows,c);d=solve(rows,c,True);aa={x['method']:x for x in a['results']};dd={x['method']:x for x in d['results']}
        self.assertLessEqual(aa['exact_relaxed']['train_objective'],aa['exact_ir']['train_objective']+1e-10)
        for k in aa:
            self.assertEqual(aa[k]['groups'],dd[k]['groups']);self.assertTrue(np.allclose(aa[k]['objective_vector'],dd[k]['objective_vector'],atol=1e-8));self.assertAlmostEqual(sum(aa[k]['comp']),0,places=9)
            self.assertGreaterEqual(aa[k]['objective']+1e-9,a['external_unpaid_lower_bound'])
    def test_positive_negative_economic_controls(self):
        c=case(self.cfg(),'core','US_FDIC','2025-06-30',2,1,{'fee':0.,'transfer_cap':1.,'comp_cap':1.},20)
        p=Problem(fixture(),c,12,24);p.P=csr_matrix((2,2));p.b=np.array([.2,.2]);p.den=.4;p.ext=np.ones(2);p.eq=np.array([.3,.3]);e=np.array([[.05,.35]])
        base=p.base(e);a=p.evaluate([(0,1)],e,e,base,base)
        self.assertAlmostEqual(base['loss'][0],.375);self.assertAlmostEqual(a['objective'],0.);self.assertTrue(a['ir']);self.assertAlmostEqual(a['comp'].sum(),0.)
        p.case=dict(p.case,comp_cap=0.);b=p.evaluate([(0,1)],e,e,base,base);self.assertFalse(b['ir'])
        no=np.array([[.4,.4]]);bb=p.base(no);v=p.evaluate([(0,1)],no,no,bb,bb);self.assertAlmostEqual(v['objective'],0.)
    def test_compensation_accumulated_infeasibility(self):
        # v5.0.1 accepted two negative-surplus groups within the old 1e-10
        # local tolerance, then created 1.2e-10 unbacked compensation.
        for mode in ('nash','minimal'):
            p=Problem.__new__(Problem);p.n=4;p.eq=np.ones(4);p.case={'comp_cap':.25,'settlement':mode}
            ok,comp,_=p.compensation([(0,1),(2,3)],np.array([[-6e-11,0.,-6e-11,0.]]),{'u':np.zeros((1,4))})
            self.assertFalse(ok);self.assertTrue(np.array_equal(comp,np.zeros(4)))
    def test_compensation_near_boundary_and_no_cap(self):
        for mode in ('nash','minimal'):
            p=Problem.__new__(Problem);p.n=2;p.eq=np.array([.5,.5]);p.case={'comp_cap':1.,'settlement':mode}
            def run(g):return p.compensation([(0,1)],np.array([g]),{'u':np.zeros((1,2))})
            for g in ([-.5,.5],[-1e-14,1e-14],[-.1,.2],[0.,0.]):
                ok,comp,_=run(g);self.assertTrue(ok);self.assertAlmostEqual(math.fsum(comp),0.,places=15);self.assertTrue(np.all(np.asarray(g)+comp>=-1e-15))
            for g in ([-.5,.5-5e-14],[-.50000000000001,.6],[-1e-14,0.]):
                ok,comp,_=run(g);self.assertFalse(ok);self.assertTrue(np.array_equal(comp,np.zeros(2)))
            p.case['comp_cap']=0.
            ok,comp,_=run([.1,.2]);self.assertTrue(ok);self.assertTrue(np.allclose(comp,0.,atol=1e-15))
            ok,comp,_=run([-1e-14,.2]);self.assertFalse(ok);self.assertTrue(np.array_equal(comp,np.zeros(2)))
    def test_compensation_waterfill_knot_and_many_coalitions(self):
        p=Problem.__new__(Problem);p.n=4;p.eq=np.array([0.,3e-10,0.,3e-10]);p.case={'comp_cap':1.,'settlement':'nash'}
        # Feasible, but the old tolerance on active-set breakpoints could
        # over-allocate utility at this knot, once per coalition.
        g=np.array([0.,5e-10,0.,5e-10])
        ok,t,_=p.compensation([(0,1),(2,3)],g[None,:],{'u':np.zeros((1,4))})
        self.assertTrue(ok);self.assertTrue(np.allclose(g+t,2.5e-10,rtol=1e-12,atol=0.));self.assertLessEqual(abs(math.fsum(t)),1e-24)
        p.n=2000;p.eq=np.full(2000,1e-4);g=np.tile([-5e-11,6e-11],1000);groups=[(i,i+1) for i in range(0,2000,2)]
        ok,t,_=p.compensation(groups,g[None,:],{'u':np.zeros((1,2000))})
        self.assertTrue(ok);self.assertLessEqual(abs(math.fsum(t)),1e-20);self.assertTrue(np.all(g+t>=-1e-24));self.assertTrue(np.allclose((g+t).reshape(-1,2),5e-12,rtol=1e-12,atol=0.))
    def test_compensation_mixed_scale_properties(self):
        r=np.random.default_rng(20261129)
        for mode in ('nash','minimal'):
            for _ in range(400):
                n=int(r.integers(2,7));scale=10.**r.uniform(-14,-1);g=r.normal(0,scale,n);cap=r.uniform(0,scale*2,n)
                p=Problem.__new__(Problem);p.n=n;p.eq=cap;p.case={'comp_cap':1.,'settlement':mode}
                ok,t,_=p.compensation([tuple(range(n))],g[None,:],{'u':np.zeros((1,n))})
                expected=math.fsum([*np.minimum(np.maximum(g,0),cap), *np.minimum(g,0)])>=0
                self.assertEqual(ok,expected)
                if ok:
                    eps=128*np.finfo(float).eps*math.fsum(np.abs(g));self.assertLessEqual(abs(math.fsum(t)),eps);self.assertTrue(np.all(g+t>=-eps));self.assertTrue(np.all(t>=-cap-eps))
                    if mode=='nash':
                        lower=np.maximum(g-cap,0);net=g+t;free=net>lower+eps
                        if np.any(free):self.assertLessEqual(np.ptp(net[free]),eps);self.assertTrue(np.all(net[~free]>=net[free][0]-eps))
                else:self.assertTrue(np.array_equal(t,np.zeros(n)))
    def test_budget_and_strategy(self):
        cfg=self.cfg();c=case(cfg,'strategic','US_FDIC','2025-06-30',10,1,{'noise':.15},24,['no_pool','dense','adaptive']);o=solve(fixture(),c)
        self.assertEqual(len(o['results']),7);self.assertTrue(all(x['search_calls']<=24 for x in o['results']));self.assertEqual(sum('manipulation_gain_bp' in x for x in o['results']),4)
    def test_shock_holdout_and_common_structure(self):
        cfg=self.cfg();c=case(cfg,'structure','US_FDIC','2025-06-30',10,2,{'topology':'modular'},12);d=dict(c,topology='random');a=Problem(fixture(),c,12,24);b=Problem(fixture(),d,12,24)
        self.assertTrue(np.array_equal(a.train,b.train));self.assertFalse(np.array_equal(a.train,a.test[:12]));self.assertEqual(len({x['bank'] for x in a.banks}),10)
        large=Problem(fixture(),dict(c,n=25),12,24);self.assertEqual([x['bank'] for x in a.banks],[x['bank'] for x in large.banks][:10])
    def test_data_schema(self):
        self.assertEqual(date('20250630'),'2025-06-30');self.assertEqual(date('2025Q2'),'2025-06-30');self.assertEqual(map_columns([{'region':'EU','date':'2025-06-30','bank_id':'x','assets':100,'liabilities':90,'cash':20,'equity':10}])['bank'],'bank_id')
        with self.assertRaises(RuntimeError):validate_record('EU','2025-06-30','x',100,90,120,10,'test')
    def test_frozen_fdic_and_wrong_date(self):
        cfg=dict(CFG,fdic_dates=['2025-06-30'],fdic_min_valid_per_date=2)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);make_fdic_fixture(p,2);rows,cov=fdic(p,p/'run',cfg);self.assertEqual(len(rows),2);self.assertFalse(cov['2025-06-30']['publisher_total_verified'])
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);make_fdic_fixture(p,2,wrong_date=True)
            with self.assertRaises(RuntimeError):fdic(p,p/'run',cfg)
    def test_frozen_fdic_hash_missing_and_duplicate(self):
        cfg=dict(CFG,fdic_dates=['2025-06-30'],fdic_min_valid_per_date=2)
        for variant in ('tamper','missing','duplicate'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as t:
                p=Path(t);f=make_fdic_fixture(p,2,duplicate=variant=='duplicate')
                if variant=='tamper':f.write_bytes(f.read_bytes()+b'\n')
                if variant=='missing':f.unlink()
                with self.assertRaises(RuntimeError):fdic(p,p/'run',cfg)
    def test_data_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);root=p/'new';root.mkdir();run=root/'run';run.mkdir()
            with self.assertRaises(RuntimeError):prepare(root,run,CFG)
            self.assertEqual(json.loads((run/'data'/'DATA_GATE.json').read_text())['status'],'BLOCKED_DATA')
    def test_plan_and_coverage(self):
        cfg=dict(self.cfg(),core_seeds=2,mechanism_seeds=1,sensitivity_seeds=1,oracle_seeds=1,strategy_seeds=1);rows=fixture();p=make_plan(rows,cfg);self.assertEqual(p,make_plan(rows,cfg));self.assertTrue(all(x['n']<=len(rows) for x in p));self.assertEqual(len({x['id'] for x in p}),len(p));self.assertTrue(pilot_plan(rows,cfg,p))
if __name__=='__main__':unittest.main()
