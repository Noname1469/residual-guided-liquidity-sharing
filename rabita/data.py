"""Only exact frozen v4 bytes and hash-bound user-supplied FDIC CSV exports."""
import csv,datetime,io,json,math,os,re,shutil,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from .util import atomic,load,sha,utc,require
ALIASES={
 'region': ['region','country','country_code','jurisdiction','market'],
 'date':['date','report_date','reporting_date','as_of','period','reporting_period','quarter','repdte'],
 'bank':['bank_id','bank','id','entity_id','institution_id','lei','lei_code','cert','bank_key','bank_code','bank_name','name'],
 'assets':['assets','asset','total_assets','assets_total','assets_value','assets_mn','assets_m','assets_usd','assets_native','assets_local','total_assets_mn','a'],
 'liabilities':['liabilities','liab','total_liabilities','liabilities_total','liabilities_mn','liabilities_m','liabilities_usd','liabilities_native','liabilities_local','l'],
 'cash':['cash','cash_and_equivalents','cash_and_cash_equivalents','cash_equiv','cash_equivalents','cash_and_cash_equiv','cash_and_balances_at_central_banks','cash_and_due_from_banks','cash_balances','cash_and_balances','cash_mn','cash_m','cash_usd','cash_native','cash_local','chbal','c'],
 'equity':['equity','eq','eqtot','total_equity','equity_total','equity_mn','equity_m','equity_usd','equity_native','equity_local','e']}
# Explicit additional spelling variants, not inferred fields.
for key in ('assets','liabilities','cash','equity'):
    ALIASES[key] += [name+s for name in (key, 'total_'+key) for s in ('_millions','_million','_thousands','_raw','_reported','_local_mn','_local_m','_lc','_lc_mn','_million_lcu','_lcu','_lcu_mn','_usd_mn','_usd_m','_base')]
ALIASES['liabilities'] += ['liab_mn','liab_m','liab_local','liab_raw','liabilities_musd']
ALIASES['cash'] += ['cash_and_equivalents_mn','cash_and_cash_equivalents_mn','cash_musd']
ALIASES['assets'] += ['assets_musd']
ALIASES['equity'] += ['equity_musd']
REGION={'USA':'US','UNITED STATES':'US','RUSSIA':'RU','RUS':'RU','EUR':'EU','EUROPE':'EU','EUROPEAN UNION':'EU','CHINA':'CN','CHN':'CN','UAE':'AE','ARE':'AE','UNITED ARAB EMIRATES':'AE'}
def norm(x): return re.sub(r'[^a-z0-9]+','_',str(x).strip().lower()).strip('_')
def date(x):
    s=str(x).strip(); s=s.split('T')[0].split(' ')[0]
    for fmt in ('%Y-%m-%d','%Y%m%d','%Y/%m/%d','%m/%d/%Y','%Y-%m','%Y%m'):
        try:
            d=datetime.datetime.strptime(s,fmt).date()
            if fmt in ('%Y-%m','%Y%m'):
                import calendar
                d=d.replace(day=calendar.monthrange(d.year,d.month)[1])
            return d.isoformat()
        except ValueError: pass
    m=re.fullmatch(r'(\d{4})[- ]?Q([1-4])',s,re.I)
    if m: return m[1]+['-03-31','-06-30','-09-30','-12-31'][int(m[2])-1]
    raise ValueError('Unrecognized date '+s)
def number(x):
    s=str(x).strip()
    if ',' in s:
        require(bool(re.fullmatch(r'[+-]?\d{1,3}(,\d{3})+(\.\d+)?',s)),'Ambiguous comma-formatted number');s=s.replace(',','')
    x=float(s);require(math.isfinite(x),'Nonfinite numeric value');return x

def read_rows(p):
    with p.open('rb') as f: prefix=f.read(4)
    if prefix==b'PAR1': raise RuntimeError('Frozen panel is Parquet; supported input CSV/JSON; do not convert before verifying original SHA. Adapter revision required.')
    if prefix[:2]==b'\x1f\x8b':
        import gzip
        with gzip.open(p,'rt',encoding='utf-8-sig') as f:s=f.read()
    else:s=p.read_text(encoding='utf-8-sig')
    if s.lstrip().startswith(('[','{')):
        try:
            v=json.loads(s)
        except json.JSONDecodeError: return [json.loads(l) for l in s.splitlines() if l.strip()]
        if isinstance(v,dict):
            keys=[k for k in ('rows','data','panel','records') if isinstance(v.get(k),list)]
            require(len(keys)==1,'Unknown JSON panel schema');v=v[keys[0]]
        require(isinstance(v,list) and v and isinstance(v[0],dict),'Invalid panel records'); return v
    dialect=csv.Sniffer().sniff(s[:8192],delimiters=',;\t');return list(csv.DictReader(io.StringIO(s),dialect=dialect))

def find_panel(v4,expected):
    # Search only prior immutable version, never descend into environments or result trees.
    candidates=[]
    for d,dirs,names in os.walk(v4):
        dirs[:]=[x for x in dirs if not x.startswith('.') and x not in {'venv','__pycache__','results','runtime','site-packages'}]
        for name in names:
            p=Path(d)/name
            if p.is_file() and not p.is_symlink() and 1000<=p.stat().st_size<=200_000_000 and (p.suffix.lower() in {'.csv','.tsv','.json','.jsonl','.parquet','.txt','.gz'} or 'panel' in name.lower()): candidates.append(p)
    for p in sorted(candidates,key=lambda p:('panel' not in p.name.lower(),str(p))):
        if sha(p)==expected: return p
    # Prior full result ZIP may contain exact panel; extract only matching small member.
    for zpath in sorted((v4/'results').glob('*_RESULTS.zip')):
        with zipfile.ZipFile(zpath) as z:
            for i in z.infolist():
                if 'panel' not in i.filename.lower() or not 1000<=i.file_size<=200_000_000: continue
                import hashlib
                b=z.read(i)
                if hashlib.sha256(b).hexdigest()==expected: return (zpath,i.filename,b)
    raise RuntimeError('Exact v4 panel SHA not found; previous data must be retained. No substitutes permitted.')

def map_columns(rows):
    heads={norm(k):k for k in rows[0]};require(len(heads)==len(rows[0]),'Ambiguous normalized column headers');mapping={}
    for field,aliases in ALIASES.items():
        matches=[heads[a] for a in aliases if a in heads]
        # Prefer specific canonical names; multiple alternate mappings are not silently inferred.
        if field=='bank' and matches:
            preferred=['bank_id','bank_key','entity_id','institution_id','lei_code','lei','cert','bank_code','id','bank','bank_name','name'];mapping[field]=next(heads[a] for a in preferred if a in heads)
        elif field in heads: mapping[field]=heads[field]
        elif len(matches)==1: mapping[field]=matches[0]
        elif field=='equity' and not matches: continue
        else: raise RuntimeError(f'Unresolved {field}: {matches}; columns={list(rows[0])}')
    return mapping

def validate_record(region,dt,bank,a,l,c,e,source):
    require(bool(bank) and str(bank).strip().lower() not in ('none','nan','null','') and region and a>0 and l>0 and 0<=c<=a*1.001 and math.isfinite(e),'Invalid balance fields')
    require(abs(a-l-e)<=max(0.005*a,1e-8),'Balance identity discrepancy >0.5% assets')
    return dict(region=region,date=dt,bank=str(bank),assets=a,liabilities=l,cash=c,equity=e,source=source)

def frozen_panel(root,run,cfg):
    old=root.parent/'LATEST_V4_0_0.txt'; require(old.is_file(),f'Missing previous-run pointer: {old}')
    lines=old.read_text().splitlines(); require(len(lines)>=2,'Bad v4 pointer')
    v4=Path(lines[0]).resolve(); require(v4.parent==root.parent and v4.name.startswith('RABITA_GLOBAL_V4_0_0_'),'Unexpected v4 location')
    prior=v4/'runs'/lines[1]; st=load(prior/'STATUS.json');require(st.get('stage')=='COMPLETE' and st.get('results_verified') is True,'v4 run not verified')
    check=load(prior/'data'/'DATA_CHECK.json');require(check.get('panel_sha256')==cfg['v4_panel_sha256'],'v4 data binding mismatch')
    archived=root/'evidence'/'v4_DATA_CHECK.json'
    require(archived.is_file() and sha(archived)==sha(prior/'data'/'DATA_CHECK.json'),'v4 DATA_CHECK no longer matches supplied ATLAS evidence')
    found=find_panel(v4,cfg['v4_panel_sha256']); raw=run/'data'/'raw'/'v4_panel_original';raw.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(found,tuple): raw.write_bytes(found[2]); origin=f'{found[0]}::{found[1]}'
    else: shutil.copyfile(found,raw);origin=str(found)
    require(sha(raw)==cfg['v4_panel_sha256'],'v4 panel copy hash mismatch')
    rows=read_rows(raw);require(len(rows)==cfg['v4_rows'],f'Unexpected v4 row count {len(rows)}')
    atomic(run/'data'/'V4_SCHEMA_DISCOVERY.json',{'columns':list(rows[0]),'source':origin,'sha256':sha(raw)});mapping=map_columns(rows); atomic(run/'data'/'V4_SCHEMA.json',{'mapping':mapping,'columns':list(rows[0]),'source':origin,'sha256':sha(raw),'original_check':check,'note':'No new source-field replay here; prior frozen panel binding verified.'})
    clean=[];excluded=Counter();seen=set()
    for r in rows:
        try:
            get=lambda k:r[mapping[k]]
            reg=str(get('region')).strip().upper();reg=REGION.get(reg,reg);dt=date(get('date'));bank=str(get('bank')).strip();a,l,c=(number(get(k)) for k in ('assets','liabilities','cash'));e=number(get('equity')) if 'equity' in mapping else a-l
            row=validate_record(reg,dt,bank,a,l,c,e,'v4_frozen');key=(reg,dt,bank)
            if key in seen: raise RuntimeError('Duplicate v4 key '+str(key))
            seen.add(key);clean.append(row)
        except (ValueError,TypeError,KeyError,RuntimeError) as ex: excluded[str(ex)[:120]]+=1
    require(len(clean)>=.95*len(rows),f'v4 invalid >5%: {excluded}')
    require(not any(k.startswith('Duplicate') for k in excluded),'Duplicate v4 key')
    counts=Counter((x['region'],x['date']) for x in clean);regs=set(r for r,d in counts);dates=set.intersection(*(set(d for rr,d in counts if rr==r) for r in regs))
    require(regs==set(cfg['v4_regions']) and len(dates)==cfg['v4_dates'] and all(counts[(r,d)]>=10 for r in regs for d in dates),'v4 coverage mismatch')
    for name in ('SOURCE_AVAILABILITY.json','SOURCE_FIELD_REPLAY.json','COVERAGE.json','DATA_CHECK.json'):
        p=prior/'data'/name
        require(p.is_file(),'Missing prior v4 source evidence '+str(p));shutil.copyfile(p,run/'data'/('V4_'+name))
    return clean,{'source':origin,'raw_sha256':sha(raw),'raw_rows':len(rows),'valid_rows':len(clean),'excluded':dict(excluded),'coverage':{f'{r}/{d}':n for (r,d),n in sorted(counts.items())},'equity_derived': 'equity' not in mapping}

def fdic(root,run,cfg):
    """Strict offline import. Never download or substitute missing quarters."""
    require(cfg.get('fdic_input_mode')=='frozen_uploaded_csv','FDIC input mode must be frozen_uploaded_csv')
    source=root/'inputs'/'fdic';manifest=source/'SOURCE_MANIFEST.json'
    m=load(manifest);require(m.get('mode')=='frozen_uploaded_csv','Invalid FDIC manifest mode')
    expected=m['dates'];require(set(expected)==set(cfg['fdic_dates']),'FDIC manifest dates differ from protocol')
    require(set(p.name for p in source.glob('*.csv'))=={d.replace('-','')+'.csv' for d in cfg['fdic_dates']},'Missing or extra FDIC CSV')
    raw=run/'data'/'raw'/'fdic';raw.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(manifest,raw/'SOURCE_MANIFEST.json')
    clean=[];coverage={};required={'CERT','REPDTE','ASSET','LIAB','EQ','CHBAL'}
    for dt in cfg['fdic_dates']:
        entry=expected[dt];name=dt.replace('-','')+'.csv';p=source/name
        require(entry['file']==name and p.is_file() and not p.is_symlink(),'Missing/unsafe FDIC file '+dt)
        require(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],'FDIC input hash/size mismatch '+dt)
        dst=raw/name;shutil.copyfile(p,dst);require(sha(dst)==entry['sha256'],'FDIC copy mismatch '+dt)
        rows=[];seen=set();invalid=Counter();total=0
        with dst.open('r',encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            require(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames) and required.issubset(reader.fieldnames),'Invalid FDIC CSV header '+dt)
            for r in reader:
                total+=1
                require(None not in r and all(x is not None for x in r.values()),'Malformed FDIC CSV row '+dt)
                require(date(r['REPDTE'])==dt,'Wrong FDIC quarter '+dt)
                bank=r['CERT'].strip();require(bank.isdigit() and int(bank)>0,'Invalid FDIC CERT '+dt)
                require(bank not in seen,'Duplicate FDIC CERT '+dt);seen.add(bank)
                try:
                    a,l,c,e=(number(r[k]) for k in ('ASSET','LIAB','CHBAL','EQ'))
                    rows.append(validate_record('US_FDIC',dt,bank,a,l,c,e,'fdic'))
                except (ValueError,TypeError,KeyError,RuntimeError) as ex:invalid[str(ex)[:120]]+=1
        require(total==entry['reported'] and len(seen)==total and total>0,'FDIC frozen row count mismatch '+dt)
        require(len(rows)>=cfg['fdic_min_valid_per_date'] and sum(invalid.values())/total<=cfg['fdic_max_invalid_fraction'],f'FDIC coverage/validity failed {dt} {len(rows)}/{total}: {invalid}')
        require(len(rows)==entry['valid'] and dict(invalid)==entry['excluded'],'FDIC local validation differs from build evidence '+dt)
        receipt={'reported':total,'valid':len(rows),'excluded':dict(invalid),'sha256':sha(dst),'bytes':dst.stat().st_size,'source_mode':'frozen_uploaded_csv','uploaded_filename':entry['uploaded_filename'],'publisher_claimed':'FDIC BankFind Financials','publisher_total_verified':False,'utc':utc()}
        atomic(raw/(name+'.receipt.json'),receipt);coverage[dt]=receipt;clean+=rows
        print('FDIC_LOCAL_PASS',dt,len(rows),'/',total,flush=True)
    return clean,coverage

def prepare(root,run,cfg):
    gate=run/'data'/'DATA_GATE.json';panel=run/'data'/'PANEL.json'
    if gate.is_file() and load(gate).get('status')=='PASS':
        g=load(gate);require(sha(panel)==g['panel_sha256'],'Prepared panel changed')
        for rel,h in g['raw_hashes'].items():require(sha(run/rel)==h,'Raw input changed '+rel)
        return load(panel)
    try:
        a,ar=frozen_panel(root,run,cfg);atomic(run/'data'/'V4_AVAILABILITY.json',ar)
        b,br=fdic(root,run,cfg);atomic(run/'data'/'FDIC_AVAILABILITY.json',br)
        rows=sorted(a+b,key=lambda r:(r['region'],r['date'],r['bank']));atomic(panel,rows)
        hashes={str(p.relative_to(run)):sha(p) for p in sorted((run/'data'/'raw').rglob('*')) if p.is_file()}
        atomic(gate,{'status':'PASS','utc':utc(),'panel_sha256':sha(panel),'rows':len(rows),'v4':ar,'fdic':br,'raw_hashes':hashes,'scope':'Frozen v4 plus FDIC snapshots; exposures and shocks reconstructed, not observed.'});return rows
    except Exception as e:
        atomic(gate,{'status':'BLOCKED_DATA','utc':utc(),'error':repr(e)});raise
