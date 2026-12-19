import sys, pathlib, json, csv, hashlib, collections, math, shutil, textwrap
ROOT=pathlib.Path(__file__).resolve().parents[1]
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=ROOT/'results'; P=ROOT/'manuscript'; F=P/'figures'; D=R; D.mkdir(exist_ok=True)
rows=list(csv.DictReader((R/'ALL_CASE_METRICS.csv').open()))
num=[k for k in rows[0] if k not in ['stage','id','branch','region','date','topology','method','train_ir']]
for r in rows:
 for k in num:r[k]=float(r[k]) if r[k] else np.nan
confirmed=[r for r in rows if r['stage']=='confirm']; pairs=collections.defaultdict(dict)
for r in confirmed:pairs[r['id']][r['method']]=r
stats=json.loads((R/'STATISTICAL_REPORT.json').read_text()); checks=[]; blocks={}
for n in [1000,2000]:
 pp=[p for p in pairs.values() if p['dense_bound']['n']==n]; bb=collections.defaultdict(list)
 for p in pp:
  a,b=p['dense_bound'],p['dense_warm']; bb[a['seed']].append([a['gain_bp']-.95*b['gain_bp'],math.log(a['cpu_seconds']/b['cpu_seconds']),a['gain_bp']])
 v=np.array([np.mean(x,axis=0) for _,x in sorted(bb.items())]); blocks[n]=v
 se=v.std(axis=0,ddof=1)/len(v)**.5; critical=t.ppf(.9875,len(v)-1)
 test={'n':n,'cases':len(pp),'seed_blocks':len(v),'mean_gain_bp':v[:,2].mean(),'cpu_ratio':np.exp(v[:,1].mean()),'cpu_upper':np.exp(v[:,1].mean()+critical*se[1]),'quality_lower':v[:,0].mean()-critical*se[0],'max_gain_difference_bp':max(abs(p['dense_bound']['gain_bp']-p['dense_warm']['gain_bp']) for p in pp),'calls_reference':sum(p['dense_warm']['search_calls'] for p in pp),'pruned':sum(p['dense_bound']['pruned_candidates'] for p in pp),'faster_cases':sum(p['dense_bound']['cpu_seconds']<p['dense_warm']['cpu_seconds'] for p in pp)}
 target=next(x for x in stats['tests'] if x['n']==n)
 assert abs(test['cpu_upper']-target['cpu_one_sided_upper_ratio'])<1e-12
 assert abs(test['quality_lower']-target['quality_one_sided_lower'])<1e-9
 checks.append(test)
oracle=json.loads((R/'ORACLE_DIAGNOSTICS.json').read_text())
om={k:float(np.mean([x[k] for x in oracle])) for k in ['economic_potential_bp','participation_gap_bp','dense_bound_search_gap_bp']}
om['realized_train_gain_bp']=om['economic_potential_bp']-om['participation_gap_bp']-om['dense_bound_search_gap_bp'];om['partition_evaluations']=sum(x['partitions'] for x in oracle)
summary={'method_rows':len(rows),'unique_cases':len(set(r['id'] for r in rows)),'primary_recalculated':checks,'oracle':om,'scope':'Recalculation from all-case metrics; audit-lite contains a sample of raw cases, not all raw outputs. No full experiment rerun.'}
(D/'recalculation.json').write_text(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#334155','text.color':'#163047','xtick.color':'#475569','ytick.color':'#475569','pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
C=['#247C98','#D98242','#4E9A76','#7868A6']; names=['1,000','2,000']
def layout():
 fig,ax=plt.subplots(2,3,figsize=(7.2,5.6),layout='constrained');return fig,ax.ravel()
def decorate(ax,titles):
 for i,(a,s) in enumerate(zip(ax,titles)):
  a.set_title(chr(97+i)+'  '+textwrap.fill(s,26),loc='left',fontsize=9,pad=10);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)
fig,ax=layout();decorate(ax,['Held-out objective improvement','CPU ratio vs warm reference','Distribution across seed blocks','Clearing evaluations avoided','Gain by fixed reporting date','CPU seconds per case'])
means=[x['mean_gain_bp'] for x in checks];ses=[blocks[n][:,2].std(ddof=1)/16 for n in [1000,2000]]
ax[0].bar(names,means,color=C[0],width=.55,yerr=np.array(ses)*t.ppf(.975,255),capsize=4);ax[0].set_ylabel('Improvement (bp of liabilities)')
for i,x in enumerate(checks):ax[0].text(i,means[i]+25,f'{means[i]:.1f}',ha='center',fontsize=9)
ax[0].set_ylim(0,540)
for i,x in enumerate(stats['tests']):
 ci=x['cpu_ratio_descriptive_ci95'];m=x['cpu_geomean_ratio'];ax[1].errorbar(m,i,xerr=[[m-ci[0]],[ci[1]-m]],fmt='o',color=C[i],capsize=4)
ax[1].axvline(.8,color='#9A4A48',ls='--',lw=1,label='20% target');ax[1].set_yticks([0,1],names);ax[1].set_xlabel('CPU ratio (95% bootstrap CI)');ax[1].legend(fontsize=7.5,loc='lower right')
for i,n in enumerate([1000,2000]):
 v=np.sort(np.exp(blocks[n][:,1]));ax[2].plot(v,np.arange(1,len(v)+1)/len(v),color=C[i],label=f'n = {n:,}')
ax[2].axvline(.8,color='#9A4A48',ls='--',lw=1);ax[2].set_xlabel('CPU ratio per seed (date average)');ax[2].set_ylabel('Empirical cumulative fraction');ax[2].legend(fontsize=7.5)
for i,x in enumerate(checks):
 pr=x['pruned']/2048;ref=x['calls_reference']/2048;ax[3].bar(i,ref-pr,color=C[0]);ax[3].bar(i,pr,bottom=ref-pr,color='#CBD9DF',label='Pruned' if i==0 else None)
ax[3].set_xticks([0,1],names);ax[3].set_ylabel('Mean clearing evaluations');ax[3].legend(fontsize=7.5)
dates=sorted(set(r['date'] for r in confirmed))
for i,n in enumerate([1000,2000]):
 vals=[np.mean([r['gain_bp'] for r in confirmed if r['method']=='dense_bound' and r['n']==n and r['date']==d]) for d in dates];ax[4].plot(range(8),vals,'o-',color=C[i],label=f'n = {n:,}')
ax[4].set_xticks(range(8),[d[:4]+('/06' if d[5:7]=='06' else '/03' if d[5:7]=='03' else '') for d in dates],rotation=45,fontsize=7.5);ax[4].set_ylabel('Improvement (bp)');ax[4].legend(fontsize=7.5)
for j,m in enumerate(['dense_warm','dense_bound']):
 vals=[np.mean([r['cpu_seconds'] for r in confirmed if r['method']==m and r['n']==n]) for n in [1000,2000]];ax[5].bar(np.arange(2)+(j-.5)*.32,vals,.32,color=C[j],label=['Warm reference','Residual pruning'][j])
ax[5].set_xticks([0,1],names);ax[5].set_ylabel('Arithmetic mean CPU seconds');ax[5].legend(fontsize=7.5);ax[5].set_ylim(0,35)
save(fig,'figure4_computation')
fig,ax=layout();decorate(ax,['Where potential is lost','Sensitivity to distress cost','Sensitivity to compensation cap','Held-out member IR violations','Selected profitable deviations','Benefit retained by robust settlement'])
vals=[om['realized_train_gain_bp'],om['participation_gap_bp'],om['dense_bound_search_gap_bp']];left=0
for j,(v,l) in enumerate(zip(vals,['Realized','Participation gap','Search gap'])):
 ax[0].barh([0],v,left=left,color=C[j],label=l)
 if j<2: ax[0].text(left+v/2,0,f'{v:.1f}',ha='center',va='center',color='white',fontsize=7.5)
 else: ax[0].annotate(f'{v:.1f}',xy=(left+v/2,.4),xytext=(left-40,.65),ha='center',fontsize=7.5,arrowprops={'arrowstyle':'-','color':'#51616d','lw':.7})
 left+=v
ax[0].set_yticks([]);ax[0].set_xlabel('Mean training gain (bp)');ax[0].legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,1));ax[0].set_ylim(-.5,1.65)
base={'distress':2.,'fee':.002,'comp_cap':.25,'topology':'modular','degree':8.,'rho':.25,'severity':.08,'due':.14,'reserve':.7,'mobilization':.045,'cap':4.}
sensitivity=[]
for col,a in [('distress',ax[1]),('comp_cap',ax[2])]:
 valid=[r for r in rows if r['stage']=='sensitivity' and r['method']=='dense_bound' and all(r[k]==v for k,v in base.items() if k!=col)]
 for j,n in enumerate([50,250]):
  xx=sorted(set(r[col] for r in valid));yy=[np.mean([r['gain_bp'] for r in valid if r[col]==x and r['n']==n]) for x in xx];a.plot(xx,yy,'o-',color=C[j],label=f'n = {n}')
  sensitivity.extend({'parameter':col,'value':x,'n':n,'gain_bp':float(y)} for x,y in zip(xx,yy))
 a.set_xlabel('Distress penalty λ' if col=='distress' else 'Cap as fraction of equity');a.set_ylabel('Held-out improvement (bp)');a.legend(fontsize=7.5)
mech=json.loads((D/'MECHANISM_REPORT.json').read_text());mm=[x for x in mech if x['stage']=='confirm_mechanism']
for j,method in enumerate(['dense_bound','dense_bound_robust']):
 vv=[100*np.mean([r['member_ir_fraction'] for r in rows if r['stage']=='confirm_mechanism' and r['n']==n and r['method']==method]) for n in [50,250]];ax[3].bar(np.arange(2)+(j-.5)*.32,vv,.32,color=C[j],label=['Mean-based','Block-conservative'][j])
 vv=[100*x['metrics'][('nash' if j==0 else 'robust')+'_fraction_selected_gain_gt_1bp']['mean'] for x in mm];ax[4].bar(np.arange(2)+(j-.5)*.32,vv,.32,color=C[j])
for a in [ax[3],ax[4]]:a.set_xticks([0,1],['50 banks','250 banks'])
ax[3].set_ylabel('Mean fraction of members (%)');ax[3].legend(fontsize=7.5);ax[3].set_ylim(0,15);ax[4].set_ylabel('Tested targets (%)');ax[4].set_ylim(0,55)
rat=[100*x['metrics']['robust_gain_bp']['mean']/x['metrics']['nash_gain_bp']['mean'] for x in mm];ax[5].bar(['50 banks','250 banks'],rat,color=C[2],width=.55);ax[5].axhline(90,color='#9A4A48',ls='--',lw=1);ax[5].set_ylabel('Ratio of mean improvements (%)');ax[5].set_ylim(0,110)
for i,v in enumerate(rat):ax[5].text(i,v-9,f'{v:.1f}%',ha='center',color='white',weight='bold')
save(fig,'figure5_mechanisms');(D/'sensitivity_plot_data.json').write_text(json.dumps(sensitivity,indent=2))
print(json.dumps(summary,indent=2));print('FIGURES WRITTEN')
