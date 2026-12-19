import json,time
from types import SimpleNamespace
from fractions import Fraction as F
import full_r2_precision as a
from experiment.boundary_audit import rational_clear
from scipy.sparse import csr_matrix
np=a.np
checks=0
start=time.perf_counter()
for seed in range(8):
    rng=np.random.default_rng(seed);P=rng.uniform(0,1,(4,4));np.fill_diagonal(P,0);P=P/P.sum(axis=1)[:,None]*[0.,.02,.7,.95][seed%4]
    b=rng.uniform(.1,2,4);e=rng.uniform(0,2,(3,4));fee=rng.uniform(0,.01,3)
    p=SimpleNamespace(P=csr_matrix(P),b=b,n=4,case={'distress':2.},den=float(b.sum()))
    exact=[];utilities=[]
    Pr=[[F(float(x)) for x in row] for row in P];br=[F(float(x)) for x in b];w=[1-sum(row) for row in Pr]
    for es,f in zip(e,fee):
        er=[F(float(x)) for x in es];q=rational_clear(Pr,br,er)
        exact.append((sum((bi-qi)*wi for bi,qi,wi in zip(br,q,w))+F(float(f)))/sum(br))
        inc=[sum(Pr[j][i]*q[j] for j in range(4)) for i in range(4)]
        utilities.append([max(er[i]+inc[i]-q[i],0)-2*(br[i]-q[i]) for i in range(4)])
    for k in [256,384]:
        engine=a.Certificate(p,k);v=engine.value(e,fee,np.broadcast_to(b,e.shape).copy())
        mean=sum(exact)/len(exact);assert abs(mean-v['objective'])<=v['objective_error'];checks+=1
        for i in range(4):
            u=sum(row[i] for row in utilities)/len(utilities)
            assert abs(u-v['utility'][i])<=v['utility_error'];checks+=1
report={'status':'PASS','independent_exact_active_set_comparisons':checks,'networks':8,'scenario_counts':3,'precisions_bits':[256,384],'contraction_regimes':[0,.02,.7,.95],'wall_seconds':time.perf_counter()-start,'scope':'Enclosure implementation tested against independently enumerated rational clearing solutions; not proof of all application inputs'}
a.save(a.OUT/'ENCLOSURE_TESTS.json',report);print(json.dumps(report,indent=2))
