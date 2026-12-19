from pathlib import Path
import json,csv,hashlib,shutil
from fractions import Fraction as F
B=Path(__file__).resolve().parents[1]; H=B/'review/r3/precision'; R=B/'results/r2/full_r2_NEW'
def load(p): return json.loads(p.read_text())
summary=load(H/'SUMMARY.json'); issues=[]; rows=[]; cache={}; stage={}; stored_checks=0; improvement_checks=0; slack_uncertain=[]
for path in sorted((H/'decisions').glob('*.json')):
 d=load(path); cid=d['case']; a=d['attempt']
 if cid not in cache:cache[cid]={m:load(R/(cid+'_diagnostic_0_'+m+'.json')) for m in ['warm','transfer','capped','residual']}
 raw=cache[cid]; ev=raw['warm']['events'][a-1]
 ncommits=sum(t[0]<a for t in raw['warm']['trace'])
 if 'all_residual_transfer_differences' in d['selection']:
  key='initial' if ncommits==0 else 'after_commitment'; stage[key]=stage.get(key,0)+1
 for k,v in d['precision'].items():
  lo,hi=[F(x['fraction']) for x in v['gain_interval']]
  improve='yes' if lo>F(1e-12) else 'no' if hi<=F(1e-12) else 'unresolved'
  expected='yes' if ev['computed_gain']>1e-12 else 'no'; improvement_checks+=1
  if improve!=expected:issues.append([cid,a,k,'improvement',expected,improve])
  tl,th=[F(x['fraction']) for x in v['threshold_interval']]
  for m in ['transfer','capped','residual']:
   e=raw[m]['events'][a-1]; bound=F(e['bound']); l=tl-F(1e-8)-bound; h=th-F(1e-8)-bound
   pred='reject' if l>0 else 'retain' if h<=0 else 'unresolved'; expect='reject' if e['rejected'] else 'retain'; stored_checks+=1
   if pred!=expect:issues.append([cid,a,k,m,'stored_bound_predicate',expect,pred])
  if d['float_ir']:
   sl,sh=[F(x['fraction']) for x in v['minimum_member_slack_fixed_float_comp_interval']]
   if sl<0<=sh:slack_uncertain.append([cid,a,k,'interval_crosses_zero',float(sl),float(sh)])
  rows.append([cid,a,k,ncommits,improve,expected,v['reference_ir'],d['float_ir'],v['gain_float_error_upper']['approx'],v['gain_interval_width']['approx']])
with (H/'DECISION_REGISTER.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','attempt','bits','prior_commitments','certified_improves','stored_improves','certified_ir','stored_ir','gain_error_upper','gain_interval_width']);w.writerows(rows)
out={'status':'PASS' if not issues else 'REVIEW_REQUIRED','stored_bound_predicate_checks':stored_checks,'improvement_checks':improvement_checks,'differential_events_by_incumbent_stage':stage,'issues':issues,'fixed_comp_slack_intervals_crossing_zero':slack_uncertain,'scope':'Same 109 selected states; does not certify every candidate ranking or data construction.'}
(H/'SUPPLEMENT.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
for f in ['full_r2_precision.py','test_full_r2_precision.py','precision_supplement.py']:shutil.copy2(B/'analysis'/f,H/f)
