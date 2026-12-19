"""Seed-blocked inference; fixed date contexts; no population claims."""
import csv,json,math,collections
import numpy as np
from .util import atomic,seed

def ci(x,B,tag):
    x=np.array(x,float)
    if len(x)<2:return {'mean':float(x.mean()) if len(x) else None,'ci95':None,'seed_blocks':len(x)}
    r=np.random.default_rng(seed('bootstrap',tag));m=x[r.integers(len(x),size=(B,len(x)))].mean(axis=1)
    return {'mean':float(x.mean()),'ci95':np.quantile(m,[.025,.975]).tolist(),'seed_blocks':len(x),'se':float(x.std(ddof=1)/np.sqrt(len(x)))}

def report(run,plan,cfg):
    fields=['id','branch','region','date','n','seed','topology','degree','interbank','due','reserve','mobilization','severity','rho','fee','distress','comp_cap','settlement','transfer_cap','neighbors','cap','noise','budget','method','objective','mean_loss','total_unpaid','cvar95','fee_cost','transfer','defaults','gain_bp','loss_gain_bp','train_gain_bp','member_ir_fraction','all_ir_fraction','member_min_gain','target_gain','comp_l1','search_calls','candidate_count','overlap_skips','ir_rejections','improving_candidates','accepted_groups','member_count','train_objective','train_ir','cpu_seconds','wall_seconds','external_unpaid_lower_bound','manipulation_gain_bp','partitions','feasible_partitions','graph_edges','within_planted','within_detected']
    groups=collections.defaultdict(list);exact=[];strategy=[];bound_rows=[];core=collections.defaultdict(lambda:collections.defaultdict(list));opportunity=collections.defaultdict(list);primary=collections.defaultdict(lambda:collections.defaultdict(list));rpt=run/'report';rpt.mkdir(exist_ok=True)
    from .util import load
    with (rpt/'ALL_CASE_METRICS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for c in plan:
            o=load(run/'cases'/(c['id']+'.json'));by={x['method']:x for x in o['results']};base=by['no_pool']
            for x in o['results']:
                row={k:c[k] for k in fields if k in c};row.update({k:x[k] for k in fields if k in x and k!='fee'});row['fee_cost']=x['fee'];row['external_unpaid_lower_bound']=o['external_unpaid_lower_bound'];row.update(graph_edges=o['graph']['edges'],within_planted=o['graph']['within_planted'],within_detected=o['graph']['within_detected']);w.writerow(row)
                # Separate methods and branch parameter strata, avoid collapsing design changes.
                key=(c['branch'],c['region'],c['n'],c['topology'],c['degree'],c['interbank'],c['due'],c['reserve'],c['mobilization'],c['severity'],c['rho'],c['fee'],c['comp_cap'],c['settlement'],c['neighbors'],c['cap'],c['noise'],c['budget'],x['method']);groups[key].append((x['gain_bp'],x['mean_loss'],x['accepted_groups']>0,x['search_calls'],x['member_ir_fraction'],x['cpu_seconds'],x['cvar95']))
            if c['branch']=='core':
                for x in o['results']:core[c['region']][(c['n'],x['method'])].append((x['gain_bp'],float(x['accepted_groups']>0),x['cpu_seconds']))
                a=by['adaptive'];d=by['dense'];r=by['dense_relaxed'];bound_rows.append({'id':c['id'],'region':c['region'],'date':c['date'],'n':c['n'],'seed':c['seed'],'baseline_objective_bp':base['objective']*1e4,'potential_upper_bound_bp':(base['objective']-o['external_unpaid_lower_bound'])*1e4,'relaxed_candidate_heldout_gain_bp':r['gain_bp'],'dense_candidate_heldout_gain_bp':d['gain_bp'],'adaptive_heldout_gain_bp':a['gain_bp'],'dense_train_opportunity_bp':d['train_gain_bp'],'adaptive_train_gain_bp':a['train_gain_bp']})
                opportunity[(c['region'],c['n'])].append((d['train_gain_bp']>cfg['practical_gain_bp'],a['gain_bp'],d['gain_bp'],a['cpu_seconds']/max(d['cpu_seconds'],1e-12)))
                for n1,n2 in [('adaptive','no_pool'),('adaptive','dense'),('adaptive','static_sparse'),('adaptive','random')]:
                    a,b=by[n1],by[n2];key=(c['region'],c['n'],n1,n2);primary[key][c['seed']].append((b['objective']-a['objective'])*1e4)
            if c['branch']=='oracle':
                r=by['exact_relaxed'];v=by['exact_ir'];a=by['adaptive'];base_tr=base['train_objective'];exact.append({'id':c['id'],'n':c['n'],'region':c['region'],'seed':c['seed'],'severity':c['severity'],'economic_potential_bp':(base_tr-r['train_objective'])*1e4,'voluntary_potential_bp':(base_tr-v['train_objective'])*1e4,'participation_gap_bp':(v['train_objective']-r['train_objective'])*1e4,'adaptive_search_gap_bp':(a['train_objective']-v['train_objective'])*1e4,'partition_count':v['partitions'],'feasible_partitions':v['feasible_partitions'],'classification':('NO_BENEFIT_IN_FIXED_POLICY' if base_tr-r['train_objective']<=1e-12 else 'IR_RESTRICTED' if base_tr-v['train_objective']<=1e-12 else 'SEARCH_GAP' if a['train_objective']-v['train_objective']>1e-12 else 'FOUND_IR_OPTIMUM')})
            if c['branch']=='strategic':
                z=[x['manipulation_gain_bp'] for x in o['results'] if 'manipulation_gain_bp' in x];strategy.append({'id':c['id'],'region':c['region'],'n':c['n'],'noise':c['noise'],'seed':c['seed'],'max_tested_gain_bp':max(z),'positive_tested_gain':max(z)>1e-8,'gains_bp':z})
    out=[]
    for k,v in sorted(primary.items()):
        xs=[np.mean(t) for _,t in sorted(v.items())];r=ci(xs,cfg['bootstrap_reps'],k);r.update(region=k[0],n=k[1],method=k[2],reference=k[3],fixed_contexts=True,contrast='reference objective minus adaptive objective, bp');r['exceeds_practical_margin']=bool(r['ci95'] and r['ci95'][0]>cfg['practical_gain_bp']);out.append(r)
    # Predeclared primary family: core n=10 and 100 plus FDIC n=1000, adaptive vs no_pool.
    # Holm-adjusted one-sided paired seed t tests against 1bp threshold; bootstrap intervals descriptive.
    from scipy.stats import t as student
    fam=[]
    for r in out:
        if (r['n'] in (10,100) or (r['region']=='US_FDIC' and r['n']==1000)) and r['reference']=='no_pool':
            se=r.get('se',0);r['p_one_sided']=float(student.sf((r['mean']-cfg['practical_gain_bp'])/se,r['seed_blocks']-1)) if se>0 and r['seed_blocks']>1 else None;fam.append(r)
    valid=sorted([r for r in fam if r['p_one_sided'] is not None],key=lambda r:r['p_one_sided']);previous=0
    for i,r in enumerate(valid):
        previous=max(previous,min(1,(len(fam)-i)*r['p_one_sided']));r['holm_p']=previous;r['primary_supported']=previous<.05 and r['exceeds_practical_margin']
    for r in fam:
        if r['p_one_sided'] is None:r['primary_supported']=False;r['test_status']='DEGENERATE_DESCRIPTIVE_ONLY'
    sk=['branch','region','n','topology','degree','interbank','due','reserve','mobilization','severity','rho','fee','comp_cap','settlement','neighbors','cap','noise','budget','method']
    with (rpt/'STRATIFIED_SUMMARIES.csv').open('w',newline='') as f:
        cols=sk+['cases','mean_gain_bp','mean_loss','coalition_frequency','mean_calls','mean_member_ir_violation','mean_cpu_seconds','mean_cvar95'];w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for k,vals in sorted(groups.items()):
            avg=np.mean(vals,axis=0);w.writerow(dict(zip(cols,list(k)+[len(vals)]+avg.tolist())))
    if bound_rows:
        with (rpt/'BOUND_DIAGNOSTICS.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(bound_rows[0]));w.writeheader();w.writerows(bound_rows)
    opp=[]
    for (r,n),vals in sorted(opportunity.items()):
        x=np.asarray(vals,float);mask=x[:,0]>0;y=x[mask];opp.append({'region':r,'n':n,'cases':len(x),'dense_training_opportunity_cases':int(mask.sum()),'fraction':float(mask.mean()),'conditional_adaptive_heldout_gain_bp':float(y[:,1].mean()) if len(y) else None,'conditional_dense_heldout_gain_bp':float(y[:,2].mean()) if len(y) else None,'paired_cpu_ratio_geomean':float(np.exp(np.log(np.maximum(x[:,3],1e-12)).mean()))})
    atomic(rpt/'OPPORTUNITY_REPORT.json',opp)
    from .figures import figures
    figures(rpt,core)
    md=['# RABITA GLOBAL v5.0.2: результаты','',f'Выполнено сценариев: {len(plan)}.','', '## Предварительно зарегистрированные сравнения','', '|Источник|n|Средний выигрыш, bp|95% CI|Holm p|Порог 1 bp подтвержден|','|---|---:|---:|---|---:|---|']
    for r in fam:md.append(f"|{r['region']}|{r['n']}|{r['mean']:.6g}|{r['ci95']}|{r.get('holm_p')}|{r['primary_supported']}|")
    md+=['','## Ограничения','Результаты условны относительно модели ликвидности, реконструированных сетей и фиксированных срезов отчётности.','Точный поиск доказывает оптимальность только внутри заданной конечной модели.','Стратегические тесты не доказывают совместимость стимулов.','Инженерный статус не является разрешением на публикацию; независимый научный аудит обязателен.']
    (rpt/'RESULTS_RU.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    atomic(rpt/'ORACLE_DIAGNOSTICS.json',exact);atomic(rpt/'STRATEGIC_DIAGNOSTICS.json',strategy)
    atomic(rpt/'STATISTICAL_REPORT.json',{'primary_family':'core n=10 and n=100 in each eligible source stratum plus n=1000 US_FDIC, adaptive vs no_pool; paired seed-block t against 1bp, Holm; no claim if variance degenerates','primary':fam,'all_core_contrasts_exploratory':out,'cases':len(plan),'oracle_cases':len(exact),'strategic_cases':len(strategy),'practical_gain_bp':cfg['practical_gain_bp'],'scope':'Fixed snapshots, simulation uncertainty over seeds, not population or temporal uncertainty; descriptive sensitivity analyses; 1 bp is a provisional planning threshold, not calibrated policy welfare.'})
