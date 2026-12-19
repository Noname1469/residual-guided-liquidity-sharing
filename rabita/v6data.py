"""Frozen-source gate and explicitly scoped FFIEC calibration. No source substitutes."""
import csv,io,zipfile,math,datetime,json,collections,re,hashlib
from pathlib import Path
import numpy as np
from .util import atomic,load,sha,require,utc
from .data import validate_record,date,number

def textfile(z,n):return io.TextIOWrapper(z.open(n),encoding='utf-8-sig',errors='strict',newline='')
def require_keys(h,keys,label): require(set(keys)<=set(h or []),'Missing fields '+label+': '+str(set(keys)-set(h or [])))
def ffiec(root,run,dev,hold):
    p=root/'inputs/aux/FFIEC_Call_Reports_29_quarters.zip'; counts={}; allrows={}; manifest=[]
    expected_sha=(root/'inputs/aux/FFIEC_bundle_SHA256.txt').read_text(encoding='utf-8-sig').split()[0].lower();require(sha(p)==expected_sha,'FFIEC supplied bundle SHA mismatch')
    with (root/'inputs/aux/FFIEC_manifest.csv').open(encoding='utf-8-sig',newline='') as f: supplied={r['Period']:r for r in csv.DictReader(f)}
    require(len(supplied)==29,'FFIEC supplied manifest period count')
    expect=set(dev+hold)|{'2007-09-30','2008-09-30','2009-09-30','2012-09-30','2016-09-30','2019-09-30','2020-03-31','2022-09-30','2024-09-30','2025-03-31'}
    require(len(expect)==29,'FFIEC expected dates mismatch')
    with zipfile.ZipFile(p) as outer:
        names=[x for x in outer.namelist() if x.endswith('.zip')];require(len(names)==29,'FFIEC 29 quarters required')
        for name in sorted(names):
            dt=datetime.datetime.strptime(re.search(r'(\d{8})\.zip$',name)[1],'%m%d%Y').date().isoformat();require(dt in expect and dt not in counts,'Unexpected FFIEC quarter '+dt)
            raw=outer.read(name);receipt=supplied[dt];require(Path(name).name==receipt['File'] and len(raw)==int(receipt['Bytes']) and hashlib.sha256(raw).hexdigest()==receipt['SHA256'].lower(),'FFIEC quarter manifest mismatch '+dt)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                require(z.testzip() is None,'FFIEC CRC failed '+dt)
                rc=[n for n in z.namelist() if re.search(r'Schedule RC \d{8}\.txt$',n,re.I)];por=[n for n in z.namelist() if re.search(r'Bulk POR \d{8}\.txt$',n,re.I)];require(len(rc)==len(por)==1,'Missing RC/POR '+dt)
                with textfile(z,por[0]) as f:
                    r=csv.DictReader(f,delimiter='\t');require_keys(r.fieldnames,['IDRSSD','FDIC Certificate Number'],'POR');mp={};ambig=set()
                    for x in r:
                        if not x.get('IDRSSD','').strip().isdigit():continue
                        id=x['IDRSSD'].strip();cert=x['FDIC Certificate Number'].strip();require(id not in mp,'Duplicate POR ID '+dt);mp[id]=cert
                with textfile(z,rc[0]) as f:
                    r=csv.DictReader(f,delimiter='\t');h=r.fieldnames;require_keys(h,['IDRSSD','RCON2170','RCON2948','RCON3210','RCON0071','RCON0081','RCONB993','RCONB987','RCONB995','RCONB989','RCON2200'],'RC');desc=next(r);seen=set();rows=[];ex=collections.Counter();scope=collections.Counter()
                    for x in r:
                        id=x['IDRSSD'].strip();require(id.isdigit() and id not in seen,'Bad/duplicate RC ID '+dt);seen.add(id)
                        # One consolidation scope for assets, capital, cash. Federal funds codes are domestic.
                        prefix='RCFD' if x.get('RCFD2170','').strip() else 'RCON'
                        try:
                            def val(key):return number(x[key])
                            a,l,e,c1,c2=[val(prefix+k) for k in ('2170','2948','3210','0071','0081')];mi=val(prefix+'3000') if x.get(prefix+'3000','').strip() else 0.
                            require(abs(a-l-e-mi)<=1.00001,'balance identity');require(a>0 and l>0 and c1>=0 and c2>=0 and c1+c2<=a*1.001,'balance ranges')
                            # Scope is explicitly recorded. RCON funds and same-scope repo are proxies, not all interbank exposures.
                            fp=val('RCONB993');fs=val('RCONB987');rp=val(prefix+'B995');rr=val(prefix+'B989');dep=val('RCFN2200' if prefix=='RCFD' else 'RCON2200')
                            require(min(fp,fs,rp,rr,dep)>=0,'negative funding field')
                            cert=mp.get(id,'');require(cert.isdigit() and int(cert)>0,'missing POR CERT')
                            rows.append(dict(rssd=id,cert=str(int(cert)),date=dt,assets=a,liabilities=l,equity=e+mi,cash=c1+c2,deposit=dep,fed_purchased=fp,fed_sold=fs,repo=rp,reverse_repo=rr,scope=prefix));scope[prefix]+=1
                        except (ValueError,TypeError,KeyError,RuntimeError) as err:ex[str(err)[:100]]+=1
                require(len(rows)>=1000,'Insufficient usable FFIEC records '+dt);allrows[dt]=rows;counts[dt]={'raw':len(seen),'usable':len(rows),'excluded':dict(ex),'scope':dict(scope),'labels':{k:desc.get(k) for k in h if k.endswith(('2170','2948','3210','3000','0071','0081','B993','B987','B995','B989','2200'))}};print('FFIEC_PASS',dt,len(rows),flush=True)
    require(set(counts)==expect,'FFIEC missing quarters')
    # Calibration only on v5 development dates, never D1. Estimate ratio using aggregate domestic funds+repo / liabilities.
    v=[x for d in dev for x in allrows[d]];ratios=[]
    for d in dev:
        v0=allrows[d];ratios.append(sum(x['fed_purchased']+x['repo'] for x in v0)/sum(x['liabilities'] for x in v0))
    beta=float(np.clip(np.median(ratios),.005,.35));require(0<beta<1,'invalid beta')
    # Observable quarterly deposit contraction proxy; only consecutive development pairs, same RSSD; exclude transformed later below if available.
    out={'development_quarters':dev,'holdout_quarters':hold,'coverage':counts,'funding_proxy_ratios':dict(zip(dev,ratios)),'beta_scenario_proxy':beta,'limitations':['Domestic purchased fed funds plus repos (including nonbank counterparties); ratio is a scenario proxy, not observed domestic interbank liability share.','No claim of historical shock calibration or actual bilateral exposures. Minority interest blank treated as 0 only for identity check; records with imbalance excluded.']}
    atomic(run/'data/FFIEC_REPORT.json',out)
    return allrows,out

def aux_gate(root,run,ffrows):
    aux=root/'inputs/aux';report={};nic={};ids=set(x['rssd'] for rows in ffrows.values() for x in rows)
    specs={'CSV_ATTRIBUTES_ACTIVE.zip':['#ID_RSSD','ID_FDIC_CERT','DT_START','DT_END'],'CSV_ATTRIBUTES_CLOSED.zip':['#ID_RSSD','ID_FDIC_CERT','DT_START','DT_END'],'CSV_RELATIONSHIPS.zip':['#ID_RSSD_PARENT','ID_RSSD_OFFSPRING','DT_START','DT_END','RELN_LVL','CTRL_IND'],'CSV_TRANSFORMATIONS.zip':['#ID_RSSD_PREDECESSOR','ID_RSSD_SUCCESSOR','DT_TRANS']}
    for name,keys in specs.items():
        with zipfile.ZipFile(aux/name) as z:
            require(len(z.namelist())==1,'Unexpected NIC archive '+name)
            with textfile(z,z.namelist()[0]) as f:
                r=csv.DictReader(f);require_keys(r.fieldnames,keys,name);n=0;matches=0;direct=0
                for x in r:
                    n+=1
                    if name.startswith('CSV_ATTRIBUTES') and x['#ID_RSSD'] in ids: matches+=1;nic.setdefault(x['#ID_RSSD'],[]).append((x['ID_FDIC_CERT'],x['DT_START'],x['DT_END']))
                    if name=='CSV_RELATIONSHIPS.zip' and (x['#ID_RSSD_PARENT'] in ids or x['ID_RSSD_OFFSPRING'] in ids):matches+=1;direct+=int(x['RELN_LVL']=='1' and x['CTRL_IND']=='1')
                    if name=='CSV_TRANSFORMATIONS.zip' and (x['#ID_RSSD_PREDECESSOR'] in ids or x['ID_RSSD_SUCCESSOR'] in ids):matches+=1
                require(n>0,'empty '+name);report[name]={'rows':n,'matched_historical_rssd_rows':matches,'direct_control_records':direct,'scope':'metadata/ownership, not bilateral financial exposures'}
        print('AUX_PASS',name,n,flush=True)
    cross={}
    for d,rows in ffrows.items():
        dt=d.replace('-','');found=0;ambig=0;exact=0
        for x in rows:
            active=[c for c,s,e in nic.get(x['rssd'],[]) if s<=dt<=e];found+=bool(active);ambig+=len(set(active))>1;exact+=x['cert'] in active
        cross[d]={'ffiec_rows':len(rows),'nic_asof_matches':found,'cert_exact_matches':exact,'ambiguous':ambig}
    report['NIC_crosswalk']=cross
    for name in ('MDRM.zip','2025_EU-wide_Transparency_exercise_Mapped_templates.xlsx','TR_Metadata.xlsx','SDD.xlsx'):
        with zipfile.ZipFile(aux/name) as z:require(z.testzip() is None,'CRC failed '+name);report[name]={'entries':len(z.namelist()),'crc':'PASS'}
    require((aux/'NPW Data Dictionary.pdf').open('rb').read(5)==b'%PDF-','NIC dictionary not PDF');report['NPW Data Dictionary.pdf']={'format':'PDF'}
    for name in ('tr_cre.csv','tr_mrk.csv','tr_sov.csv','tr_oth.csv'):
        periods=collections.Counter();banks=set();n=0
        with (aux/name).open(encoding='utf-8-sig',newline='') as f:
            r=csv.DictReader(f);require_keys(r.fieldnames,['LEI_Code','Period','Item','Amount'],name)
            for x in r:
                n+=1;periods[x['Period']]+=1;banks.add(x['LEI_Code'])
        require(set(periods)==({'202412','202506'} if name=='tr_sov.csv' else {'202409','202412','202503','202506'}),'EBA dates differ '+name);report[name]={'rows':n,'periods':dict(periods),'unique_LEIs':len(banks),'scope':'source audit only, no EBA calibrated simulation in CORE'};print('AUX_PASS',name,n,flush=True)
    # Full streamed CRC verification, no 18GB extraction. Counts bytes/newlines, not an economic aggregation.
    name='WS_LBS_D_PUB_csv_flat.zip';p=aux/name
    with zipfile.ZipFile(p) as z:
        require(len(z.namelist())==1,'Unexpected BIS archive');info=z.infolist()[0]
        with z.open(info) as f:
            header=f.readline().decode('utf-8-sig').strip().split(',');require_keys(header,['TIME_PERIOD:Time period or range','OBS_VALUE:Observation Value','L_REP_CTY:Reporting country','L_CP_SECTOR:Counterparty sector'],name);n=0;size=0;total=0
            while True:
                b=f.read(8*1024*1024)
                if not b:break
                n+=b.count(b'\n');size+=len(b)
                if size//(1024**3)>total:total=size//(1024**3);print('BIS_CRC_STREAM_GIB',total,flush=True)
        report[name]={'uncompressed_bytes':info.file_size,'data_line_count':n,'crc':'PASS','scope':'source integrity only, no BIS economic aggregation in CORE'}
    atomic(run/'data/AUX_REPORT.json',report)

def prepare(root,run,cfg):
    panel=root/'inputs/D0_PANEL.json';require(sha(panel)=='cc919446605a0ad7a434e9527b350a47f05ee79f68c79ffb2fd98c53fc27d923','D0 panel hash mismatch');d0=load(panel);require(len(d0)==107153,'D0 rows')
    dev=cfg['fdic_dates'];hold=cfg['holdout_dates'];require(not set(dev)&set(hold),'Date leakage');allfd={};stats={}
    for d in dev+hold:
        p=root/'inputs/fdic'/(d.replace('-','')+'.csv');seen=set();valid=[];invalid=collections.Counter()
        with p.open(encoding='utf-8-sig',newline='') as f:
            r=csv.DictReader(f);require_keys(r.fieldnames,['CERT','REPDTE','ASSET','LIAB','EQ','CHBAL'],str(p))
            for x in r:
                require(date(x['REPDTE'])==d,'FDIC wrong date');cert=x['CERT'].strip();require(cert.isdigit() and int(cert)>0 and cert not in seen,'FDIC duplicate or invalid CERT');seen.add(cert)
                try:valid.append(validate_record('US_FDIC',d,cert,*[number(x[k]) for k in ('ASSET','LIAB','CHBAL','EQ')],'fdic'))
                except (ValueError,RuntimeError,TypeError) as e:invalid[str(e)]+=1
        require(len(valid)>=2000 and len(valid)/len(seen)>=.95,'FDIC quality gate '+d);allfd[d]=valid;stats[d]={'rows':len(seen),'valid':len(valid),'excluded':dict(invalid),'sha256':sha(p),'split':'HOLDOUT' if d in hold else 'DEVELOPMENT'}
        print('FDIC_PASS',d,len(valid),flush=True)
    # No row addition from FFIEC; explicit matched source comparisons only.
    ff,cal=ffiec(root,run,dev,hold);comparisons={}
    for d,fd in allfd.items():
        by=collections.defaultdict(list)
        for x in ff[d]:by[x['cert']].append(x)
        matched=0;ambig=0;rat=[]
        for x in fd:
            y=by.get(x['bank'],[])
            if len(y)>1:ambig+=1
            if len(y)!=1:continue
            matched+=1;rat.append(abs(x['assets']-y[0]['assets'])/max(x['assets'],1))
        require(matched>=.8*len(fd),'FDIC/FFIEC CERT coverage below 80% '+d)
        comparisons[d]={'matches':matched,'ambiguous':ambig,'fdic_valid':len(fd),'median_relative_asset_discrepancy':float(np.median(rat)),'fraction_within_1_percent':float(np.mean(np.array(rat)<=.01))}
    # Validate equality of legacy FDIC values (normalization may be identical; compare core fields).
    orig={(r['date'],r['bank']):r for r in d0 if r['region']=='US_FDIC'}
    for d in dev:
        for x in allfd[d]:
            y=orig.get((d,x['bank']));require(y is not None and all(x[k]==y[k] for k in ('assets','liabilities','cash','equity')),'D0 FDIC mismatch '+d)
    aux_gate(root,run,ff)
    atomic(run/'data/FDIC_REPORT.json',stats);atomic(run/'data/CROSS_SOURCE_REPORT.json',comparisons)
    d1=[x for d in hold for x in allfd[d]]
    # Separate physical files; never pass D1 to screening functions.
    atomic(run/'data/HOLDOUT_PANEL.json',d1)
    atomic(run/'data/DATA_GATE.json',{'status':'PASS','rows':len(d0)+len(d1),'development_rows':len(d0),'holdout_rows':len(d1),'d0_sha256':sha(panel),'holdout_sha256':sha(run/'data/HOLDOUT_PANEL.json'),'beta_scenario_proxy':cal['beta_scenario_proxy'],'scope':'Source integrity and limited US funding-proxy calibration; EBA/BIS descriptive audit only. No claim of historical replay.'})
    return d0,d1,cal
