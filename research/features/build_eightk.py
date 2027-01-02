"""Build features/earnings_times.parquet and features/eightk.parquet from the raw 8-K tables.

  python3 build_eightk.py prep          company links + filings table + list of filings whose text we need   (1 min)
  python3 -I build_eightk.py text k 3   worker k of 3: text corpus, shard by shard                          (20 min, resumable)
  python3 build_eightk.py build         both feature files                                                   (1-2 min)

Meaning of s: public by 09:00 New York on the day of session s+1. A filing EDGAR held over (accepted after 17:30) carries no
dissemination time, so it counts as public at 09:30 on the day the SEC assigned and is tradable one session later."""
import datetime as dt, glob, json, os, re, sys, time, urllib.request
import numpy as np, pandas as pd
S = os.environ['SIGNAL_WORK'] + '/'
B, H, W, OUT = S+'b6/data/', S+'hfdata/', S+'b6/work/eightk/', S+'b6/features/'
FILINGS = f"read_parquet('{B}eightk/data/filings/*.parquet',union_by_name=true)"

# ---------------------------------------------------------------- hand-checked company links: (symbol, CIK, use from, until)
MANUAL = [
 # delisted lately, so absent from the symbol -> CIK table: found by dated ticker in secmaster
 *[(s, c, None, None) for s, c in dict(IPG='0000051644', SNV='0000018349', SOL='0001417892', IRBT='0001159167', K='0000055067',
   LNW='0000750004', VRNT='0001166388', ALE='0000066756', PGRE='0001605607', ATUS='0001702780', FI='0000798354', ODP='0000800240',
   FORD='0000038264', HBI='0001359841', HSII='0001066605', SPR='0001364885', OMI='0000075252', VTLE='0001528129', KAR='0001395942',
   SCS='0001050825', SRDX='0000924717').items()],
 # predecessors that traded under another ticker, or whose successor already existed as another company
 ('LIN', '0000884905', None, '2018-10-31'), ('BKR', '0000808362', None, '2017-07-03'), ('VTRS', '0001623613', '2015-02-27', '2020-11-16'),
 ('VTRS', '0000069499', None, '2015-02-27'), ('OVV', '0001157806', None, '2020-01-24'), ('EVRG', '0000054507', None, '2018-06-04'),
 ('DINO', '0000048039', None, '2022-03-14'), ('SBGI', '0000912752', None, '2023-06-01'), ('DXC', '0000023082', None, '2017-04-01'),
 ('PSKY', '0000813828', None, '2025-08-07'), ('SKYD', '0000813828', None, '2025-08-07'), ('PARA', '0000813828', None, '2025-08-07'),
 ('APO', '0001411494', None, '2022-01-01'), ('TKO', '0001091907', None, '2023-09-12'), ('HHH', '0001498828', None, '2023-08-11'),
 ('PRMB', '0000884713', None, '2024-11-08'), ('GEG', '0001082506', None, '2020-12-29'), ('VIP', '0001104855', None, '2021-09-14'),
 ('GREE', '0001104855', None, '2021-09-14'), ('SUPN', '0001356576', None, '2026-11-15'), ('STE', '0000815065', None, '2015-11-02'),
 ('AVGO', '0001441634', None, '2016-02-01'), ('ADEA', '0001261694', None, '2016-12-01'), ('BLK', '0001060021', None, '2006-09-29'),
 ('OZK', '0001038205', None, '2017-06-26'), ('CADE', '0000701853', None, '2017-10-31'), ('CCEP', '0001491675', '2010-10-02', '2016-05-28'),
 ('CCEP', '0000804055', None, '2010-10-02'), ('CAAS', '0001157762', None, '2025-06-30'),
 # the price series follows the earlier holder of the ticker (share price level and volume on results dates agree)
 ('B', '0000009984', None, '2025-01-27'), ('MTCH', '0001575189', '2015-11-19', '2020-07-01'), ('SOHU', '0001104188', None, '2018-05-31'),
 ('MTCH', '0000891103', None, '2015-11-19'), ('SSYS', '0000915735', None, '2012-12-01'), ('GSM', '0001383571', None, '2015-12-23'), ('SATS', '0001415404', None, '2026-06-30'),
 ('MRK', '0000064978', None, '2009-11-03'), ('HR', '0000899749', None, '2022-07-20'), ('KNX', '0000929452', None, '2017-09-08'),
 ('DD', '0000029915', None, '2017-08-31'),
]
# the company now behind the symbol counts only from this day; before it the series belongs to the entries above (or, for GOLD and ARTC, to nobody with 8-Ks)
START = {'MRK': '2009-11-03', 'HR': '2022-07-20', 'KNX': '2017-09-08', 'GOLD': '2025-12-02', 'ARTC': '2026-01-08', 'PARA': '2026-09-01',
         'SATS': '2026-07-01', 'SUPN': '2026-11-15', 'DD': '2017-08-31', 'CADE': '2021-10-29', 'MTCH': '2020-07-01'}
NOT = {('DD', '0000030554')}   # old DuPont: the DD series before 2017 is Dow Chemical's

def db(path=':memory:', ro=False):
    import duckdb
    c = duckdb.connect(path, read_only=ro); c.sql("set threads=1"); c.sql("set memory_limit='2GB'"); c.sql("set enable_progress_bar=false"); c.sql("set TimeZone='America/New_York'")
    return c

def panel():
    z = np.load(S+'bt/panel.npz', allow_pickle=True)
    return z['dates'].astype('datetime64[D]').astype(int), z['symbols'].astype(str), z['member'], np.isfinite(z['C'])

def prep():
    day, sym, mem, _ = panel(); d = day.astype('datetime64[D]')
    m = pd.DataFrame([(i, s, d[mem[:, i]].min()) for i, s in enumerate(sym) if mem[:, i].any()], columns=['n', 'symbol', 'm0'])
    if os.path.exists(W+'eightk.duckdb'): os.remove(W+'eightk.duckdb')
    c = db(W+'eightk.duckdb'); c.register('mem', m)
    c.sql(f"create table main as select distinct n,symbol,m0,cik from mem join '{H}stock_sec_filing.parquet' using(symbol)")
    c.sql(f"""create table f0 as select cik,min(d) f0 from (select cik,filing_date d from {FILINGS}
        union all select unnest(string_split(co_registrant_ciks,',')),filing_date from {FILINGS} where co_registrant_ciks<>'') group by 1""")
    c.sql(f"create table idn as select cik,value,min(valid_from) v0,max(valid_to) v1 from '{B}secmaster/data/identifiers/*.parquet' where kind='ticker' group by all")
    # predecessor = another CIK that used one of this company's tickers and stopped about when this company's own 8-Ks begin
    pred = c.sql("""select distinct m.n,m.symbol,p.cik,g.f0 b from main m join f0 g on g.cik=m.cik join idn a on a.cik=m.cik
        join idn p on p.value=a.value and p.cik<>m.cik join f0 h on h.cik=p.cik
        where g.f0>'2005-06-01' and g.f0>m.m0+interval 30 day and p.v1 between g.f0-interval 200 day and g.f0+interval 420 day and h.f0<g.f0""").df()
    pred = pred[[k not in NOT for k in zip(pred.symbol, pred.cik)]]
    man = pd.DataFrame(MANUAL, columns=['symbol', 'cik', 'a', 'b']).merge(m[['n', 'symbol']], on='symbol')
    own = c.sql('select n,symbol,cik from main').df(); hand = {x[:2] for x in MANUAL}
    own = own[[(k not in hand) or k[0] == 'MTCH' for k in zip(own.symbol, own.cik)]]; own['a'] = own.symbol.map(START)
    L = pd.concat([own, pred, man], ignore_index=True)
    L['a'] = pd.to_datetime(L.a).fillna(pd.Timestamp('1990-01-01')); L['b'] = pd.to_datetime(L.b).fillna(pd.Timestamp('2100-01-01'))
    L = L.drop_duplicates(['n', 'cik', 'a'])[['n', 'symbol', 'cik', 'a', 'b']]; c.register('L', L); c.sql("create table links as select * from L")
    # joint filings name the parent only among the co-registrants, so every named CIK counts
    c.sql(f"""create table fl as select f.accession_no acc,l.n,l.symbol,l.cik,f.form,f.items_raw items,f.accepted_at_et et,f.filing_date fd,f.report_date rd,
        f.knowledge_date at time zone 'America/New_York' kd,f.knowledge_time_basis kb,f.acceptance_zone_basis zb
        from {FILINGS} f, unnest(list_distinct(list_append(string_split(coalesce(co_registrant_ciks,''),','),f.cik))) u(k)
        join links l on l.cik=u.k and f.filing_date>=l.a and f.filing_date<l.b qualify row_number() over (partition by l.n,f.accession_no order by l.cik)=1""")
    # late 2026: the 8-K table could only guess the time zone of some filings and took the later reading (4 or 5 hours late). The earnings
    # calendar read the SEC header itself and agrees to the second on all 137,285 filings where both are exact, so its time replaces the guess.
    c.sql(f"""update fl set et=e.t, zb='filing_header', kb='edgar_acceptance_proxy', kd=case when fd=e.t::date then e.t else fd+interval 570 minute end
        from (select accession_number acc,any_value(announced_at at time zone 'America/New_York') t from '{B}ecal/data/announcements/*.parquet' group by 1) e
        where e.acc=fl.acc and fl.zb<>'edgar_feed_stated_offset'""")
    # fiscal period ends, each with the day it was on record: 10-Q/10-K filing date, or 100 days after the period for the EPS table
    c.sql(f"""create table q as select n,p,min(a) a,bool_or(k) k10 from (select m.n,try_cast(nullif(s.report_date,'') as date) p,try_cast(nullif(s.filing_date,'') as date) a,true k
        from '{H}stock_sec_filing.parquet' s join (select distinct n,symbol from links) m using(symbol) where form_type in ('10-Q','10-K','10-KT','10-QT','10-K405')
        union all select m.n,cast(report_date as date),cast(report_date as date)+100,false from '{H}stock_tailing_eps.parquet' join (select distinct n,symbol from links) m using(symbol))
        where p is not null and a>p group by all""")
    y = d.astype('datetime64[Y]').astype(int)+1970
    my = {(int(n), int(v)) for v in range(2005, 2027) for n in np.where(mem[y == v].any(0))[0]}
    f = c.sql("select n,acc,items items_raw,form,et from fl where form='8-K'").df(); yr = (f.et+pd.Timedelta(days=3)).dt.year
    f = f[[k in my for k in zip(f.n, yr)]].drop_duplicates('acc')[['acc', 'items_raw', 'form']]; f.to_parquet(W+'cand_filings.parquet')
    print('links', len(L), 'filings', c.sql('select count(*) from fl').fetchall()[0][0], 'text wanted', len(f))

# ---------------------------------------------------------------- text corpus
# Source: huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k (CC BY 4.0; 37 GB, 1998 to 2026-09-16). A shard is fetched, the passages
# we need are kept (item 5.02 text; sentences on repurchases or dividends; document length), and the shard is removed.
# tok/tokenizer.json is the file of the same name in huggingface.co/alea-institute/kl3m-004-128k-cased.
U='https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k/resolve/main/data/train-%05d-of-00112.parquet'
def byte_table():
    """Token id -> bytes. The tokenizer is a byte-level BPE, so decoding is a lookup and a join."""
    b=[*range(33,127),*range(161,173),*range(174,256)]; u=dict(zip(map(chr,b),b)); n=0
    for x in range(256):
        if x not in b: u[chr(256+n)]=x; n+=1
    j=json.load(open(W+'tok/tokenizer.json')); v=j['model']['vocab']; a={x['content']:x['id'] for x in j['added_tokens']}; t=[b'']*200000
    for s,i in {**a,**v}.items(): t[i]=bytes(u[c] for c in s) if all(c in u for c in s) else s.encode()
    return t
BUY=re.compile(r're-?purchas|buy-?\s?backs?\b|buying back',re.I); DIV=re.compile(r'dividend|distribution',re.I)
AUT=re.compile(r'authori[sz]|approv|program|plan\b|announc|increas|expand|new\b|additional',re.I); UP=re.compile(r'increas|rais|hik|boost|higher|initiat|declar',re.I)
HEAD=re.compile(r'item\s*(\d)\s*\.\s*(\d\d)',re.I)
KEY=re.compile(r'purchas|buy-?\s?back|buying back|dividend|distribution',re.I); CUT=re.compile(r'[.!?;]["”)]*\s+(?=[A-Z"“•(])|\n\s*\n')
def sentences(t):
    """Sentences on a repurchase or a payout. Only the text around a key word is split, which is what makes this quick."""
    out=[]; done=0
    for m in KEY.finditer(t):
        if m.start()<done: continue
        lo=max(done,m.start()-900); c=[x.end() for x in CUT.finditer(t,lo,m.start())]; a=c[-1] if c else lo
        e=CUT.search(t,m.end(),m.end()+900); z=e.start()+1 if e else m.end()+900; done=z
        s=re.sub(r'\s+',' ',t[a:z]).strip()
        if (BUY.search(s) and AUT.search(s)) or (DIV.search(s) and UP.search(s)): out.append(s)
        if len(out)==25: break
    return out
def sec502(t):
    hs=[(m.start(),m.group(1)+'.'+m.group(2)) for m in HEAD.finditer(t)]; out=[]
    for k,(p,c) in enumerate(hs):
        if c=='5.02':
            q=next((a for a,b in hs[k+1:] if b!='5.02'),len(t)); out.append(t[p:min(q,p+9000)])
    return re.sub(r'\s+',' ',max(out,key=len)) if out else re.sub(r'\s+',' ',t[:9000])
def shard(i,K={}):
    import pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    if not K:
        for x in ('text','shards','tok'): os.makedirs(W+x,exist_ok=True)
        if not os.path.exists(W+'tok/tokenizer.json'): urllib.request.urlretrieve('https://huggingface.co/alea-institute/kl3m-004-128k-cased/resolve/main/tokenizer.json',W+'tok/tokenizer.json')
        f=pd.read_parquet(W+'cand_filings.parquet'); K['items']=dict(zip(f.acc,f.items_raw.fillna(''))); K['TB']=byte_table()
        K['keep']=pa.array([a for a,x in K['items'].items() if re.search(r'2\.02|7\.01|8\.01|5\.02',x)])
    items,TB,keep=K['items'],K['TB'],K['keep']
    out=W+f'text/{i:05d}.parquet'
    if os.path.exists(out): return
    p=W+f'shards/{i:05d}.parquet'; t0=time.time()
    for k in range(9):
        try:
            with urllib.request.urlopen(U%i,timeout=60) as r,open(p,'wb') as o:
                while b:=r.read(1<<20): o.write(b)
            pq.ParquetFile(p); break
        except Exception as e: print(i,'retry',e,flush=True); time.sleep(15*(k+1))
    t1=time.time(); q=pq.ParquetFile(p); rows=[]
    for g in range(q.metadata.num_row_groups):
        h=q.read_row_group(g,columns=['accession','form','document_type','sequence','filing_date'])
        m=pc.and_(pc.is_in(h['accession'],keep),pc.and_(pc.equal(h['form'],'8-K'),pc.or_(pc.starts_with(h['document_type'],'8-K'),pc.match_substring_regex(h['document_type'],r'^EX-99(\.0?[123])?$'))))
        ix=pc.indices_nonzero(m)
        if not len(ix): continue
        tk=q.read_row_group(g,columns=['tokens'])['tokens'].take(ix); h=h.take(ix).to_pylist()
        for d,x in zip(h,tk):
            x=x.values.slice(0,10000).to_pylist() if x.values is not None else []
            s=b''.join([TB[v] for v in x]).decode('utf-8','replace'); main=d['document_type'].startswith('8-K'); it=items[d['accession']]
            rows.append(dict(acc=d['accession'],seq=d['sequence'],doc=d['document_type'],fdate=d['filing_date'],n=len(s),
                t502=sec502(s) if main and '5.02' in it else None, sent='\n'.join(sentences(s)) or None))
    pq.write_table(pa.Table.from_pylist(rows,schema=pa.schema([('acc','string'),('seq','int32'),('doc','string'),('fdate','date32'),('n','int32'),('t502','string'),('sent','string')])),out+'.tmp',compression='zstd')
    os.replace(out+'.tmp',out); os.remove(p); print(i,len(rows),'dl',round(t1-t0),'proc',round(time.time()-t1),flush=True)

# ---------------------------------------------------------------- what the text says
ROLE = re.compile(r"\b(chief executive|chief financial|C\.?E\.?O\b|C\.?F\.?O\b|principal (executive|financial) officer)", re.I)
GO = re.compile(r"\b(resign\w*|retire[ds]?|retirement|retiring|step(ping|ped|s)? down|departure|depart(ed|ing|s)\b|(was|been|be|is being) (removed|terminated|relieved|dismissed)|terminated (the )?(employment|his|her)|"
                r"ceas(e|ed|es|ing) (to serve|to be|serving|his|her)|separat(ed|ion) from|(will|to) leave\b|(is|be) leaving|left the company|passed away|death of|succeed(s|ed|ing)?\b|replac(e|es|ed|ing)\b)", re.I)
COME = re.compile(r"\b(appoint(ed|s|ment)?|named|elected|promot(ed|ion)|hired|has joined|will join|assum(e|ed|es|ing) the (role|position|duties|title)|will (become|serve as)|succeed(s|ed|ing)?\b)", re.I)
TERMS = re.compile(r"\b(if|in the event|event of|without cause|for cause|good reason|severance|change (in|of) control|vest(s|ed|ing)?|entitled|eligib\w+|retirement (plan|benefit|savings|eligib)\w*|unless|bonus|base salary|incentive|stock option|restricted stock|"
                   r"performance (share|goal|unit)|amend(ed|ment)|form of|non-?compet|hereby|executive shall|pro.?rata|not (the result|due)|disagreement|previously (announced|disclosed|reported)|as (previously|disclosed)|has served as|served as|prior to (joining|that|his|her))", re.I)
TITLE = re.compile(r"item\s*5\s*\.\s*02\W*|departure of (directors|certain)[^;.]{0,60}|election of (certain )?directors|appointment of (certain|principal) officers|compensatory arrangements of certain officers|principal officers|certain officers", re.I)
STOP = re.compile(r'(?<!Mr)(?<!Ms)(?<!Dr)(?<!Mrs)(?<!Inc)(?<!Jr)(?<!Sr)(?<!Corp)(?<!Co)(?<!\b[A-Z])[.;]\s+(?=[A-Z("“])')
def close(s, a, b, far=110):
    """a and b occur in s with at most `far` characters between them."""
    A = [m.span() for m in a.finditer(s)]; return any(max(x[0]-m.end(), m.start()-x[1]) <= far for m in b.finditer(s) for x in A)
def officer(t):
    """(a CEO or CFO leaves, a CEO or CFO is appointed) according to the item 5.02 text, sentence by sentence; pay clauses are skipped."""
    go = come = False; t = re.split(r'SIGNATURES?\b', t)[0]
    for s in STOP.split(TITLE.sub(' ', t)):
        if not ROLE.search(s): continue
        bare = not TERMS.search(s)
        go |= close(s, ROLE, GO) and bare; come |= close(s, ROLE, COME) and bare
    return go, come
MON = {m: i+1 for i, m in enumerate('jan feb mar apr may jun jul aug sep oct nov dec'.split())}
WHEN = re.compile(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(?:\d{1,2},?\s+)?(?:of\s+)?(20\d\d)|\b(20\d\d)\b', re.I)
def stale(s, filed, days=50):
    """The sentence dates the decision itself (words before the verb) to more than `days` before the filing."""
    for m in WHEN.finditer(s):
        if m.group(1): 
            if dt.date(int(m.group(2)), MON[m.group(1)[:3].lower()], 28) < filed-dt.timedelta(days): return True
        elif int(m.group(3)) < filed.year: return True
    return False
SHARE = re.compile(r'\b(shares?|stock|equity|units?|ADSs?|buy-?\s?backs?)\b', re.I)
NEWBUY = re.compile(r"(authori[sz]ed|approved|announced|adopted|authori[sz]es|approves|announces|authori[sz]ation (of|for|to)|increased?|expand(ed|s)?|establish(ed|es)|initiat(ed|es)).{0,160}?(re-?purchase|buy-?\s?back)|"
                    r"(re-?purchase|buy-?\s?back).{0,80}?(authori[sz]ation|program|plan).{0,80}?(was|has been|by) (increased|expanded|approved|authori[sz]ed|an additional)|new .{0,60}(re-?purchase|buy-?\s?back) (authori|program|plan)", re.I)
SIZE = re.compile(r"\$\s?[\d.,]+\s?(million|billion|[mb]n?\b)|[\d.,]+ (million )?(additional )?(shares|common|ordinary)|[\d.]+\s?(%|percent)|up to", re.I)
OLDBUY = re.compile(r"remain(s|ing|ed)|previous(ly)?|prior (authori|program)|pursuant to|under (the|its|our|this|a|an|that) |since |to date|cumulative|during the (first|second|third|fourth|quarter|year|three|six|nine|twelve)|as of |forward-looking|may be|notes?\b|debentures?|preferred|factors|settle|average price|accelerated|"
                    r"repurchased|expire|expense|net income|EPS\b|revenue|net sales|proceeds|offering|Australia|ASX", re.I)
RAISE = re.compile(r"(increas|rais|hik|boost)(e|ed|es|ing)?\b.{0,90}?\b(dividend|cash distribution|quarterly distribution)|(dividend|cash distribution|quarterly distribution)\b.{0,140}?\b(an? (\S+ ){0,4}?increase|increas(ed|ing)|raised|(up|higher) (from|than|by)|represent\w+ .{0,25}increase)|(dividend|distribution) (increase|hike|raise)", re.I)
PERSH = re.compile(r"\$\s?\d*\.\d+|\d[\d.]*\s?(cents|¢|%|percent)", re.I)
OLDDIV = re.compile(r"preferred|previous(ly)?|received|income|revenue|sales|factors|forward-looking|may be|paid (in|during)|shares? repurchase|ability to|intend|expect|future|target|funds from|interest|expense|payout ratio|cash used|compared (to|with)", re.I)
UNIT = dict(m=1e6, mm=1e6, mn=1e6, million=1e6, b=1e9, bn=1e9, billion=1e9)
MONEY = re.compile(r"\$\s?([\d,]*\.?\d+)\s?(million|billion|mm|mn|bn|m|b)?\b", re.I)
COUNT = re.compile(r"([\d,]*\.?\d+)\s?(million|billion)?\s(?:additional |outstanding |of its |common |ordinary )*(?:shares|units)", re.I)
def amount(x, u):
    x = x.replace(',', ''); return float(x)*UNIT.get((u or '').lower(), 1)
def news(sents, filed):
    """(new or larger buyback, dividend raised): None, or the sizes named ('' when none is), from the kept sentences of one document."""
    buy, div = None, None
    for s in (sents or '').split('\n'):
        if len(s) > 900 or s.count('|') > 8: continue
        if NEWBUY.search(s) and re.search(r'authori|program|plan|board', s, re.I) and SIZE.search(s) and SHARE.search(s) and not OLDBUY.search(s) and not stale(s, filed):
            z = [f'${amount(*m):.0f}' for m in MONEY.findall(s)]+[f'{amount(*m):.0f}' for m in COUNT.findall(s)]; buy = (buy or '')+''.join(x+' ' for x in z if float(x.strip('$')) >= 1e5)
        if RAISE.search(s) and PERSH.search(s) and not OLDDIV.search(s) and not stale(s, filed):
            z = [amount(*m) for m in MONEY.findall(s)]+[float(x)/100 for x in re.findall(r"(\d+\.?\d*)\s?(?:cents|¢)", s)]; z = [x for x in z if 0 < x <= 50]
            div = (div or '')+(f'{max(z):.4f} ' if z else '')
    return buy, div
def is_new(sizes, now, seen):
    """Results releases repeat old news. New = a size not named in the last 400 days (or, with no size, nothing similar for 100 days), and
    nothing counted in the last 30 days. `seen` is the company's memory and is updated here."""
    z = sizes.split(); fresh = any(now-seen.get(x, -999) > 400 for x in z) if z else now-seen.get('any', -999) > 100
    fresh &= now-seen.get('hit', -999) > 30; seen.update({x: now for x in z}, any=now)
    if fresh: seen['hit'] = now
    return fresh

def text_flags():
    """One row per filing: flags from its text. Corpus first; filings it lacks (after 2026-09-16) use the text in the 8-K tables."""
    T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(W+'text/*.parquet'))], ignore_index=True)
    have = set(T.acc); want = pd.read_parquet(W+'cand_filings.parquet'); c = db(); c.register('want', want[~want.acc.isin(have)])
    a = c.sql(f"select accession_no acc,1 seq,'8-K' doc,d.accepted_at::date fdate,text from read_parquet('{B}eightk/data/documents/*.parquet',union_by_name=true) d join want on acc=accession_no where text is not null").df()
    b = c.sql(f"select accession_no acc,2 seq,exhibit_type doc,d.accepted_at::date fdate,text from read_parquet('{B}eightk/data/exhibits/*.parquet',union_by_name=true) d join want on acc=accession_no where text is not null and exhibit_type like 'EX-99%'").df()
    N = pd.concat([a, b], ignore_index=True); it = dict(zip(want.acc, want.items_raw)); N['n'] = [len(x) for x in N.text]
    N['sent'] = ['\n'.join(sentences(x[:45000])) for x in N.text]; N['t502'] = [sec502(x) if d == '8-K' and '5.02' in it[k] else None for x, d, k in zip(N.text, N.doc, N.acc)]
    T = pd.concat([T, N.drop(columns='text')], ignore_index=True); T['fdate'] = pd.to_datetime(T.fdate).dt.date
    o = [officer(x) if isinstance(x, str) else (False, False) for x in T.t502]; w = [news(x if isinstance(x, str) else '', f) for x, f in zip(T.sent, T.fdate)]
    T['leaves'], T['comes'] = [x[0] for x in o], [x[1] for x in o]; g = T.groupby('acc')[['leaves', 'comes']].any()
    for i, k in enumerate(('buy', 'div')):
        T[k] = pd.Series([x[i] for x in w], index=T.index, dtype=object); g[k] = T[T[k].notna()].groupby('acc')[k].agg(''.join)
    g['xlen'] = T[T.doc.str.startswith('EX-99')].groupby('acc').n.sum(); return g

# ---------------------------------------------------------------- time rules
E0 = dt.date(1970, 1, 1)
def split(et):
    e = np.asarray(et, 'datetime64[s]'); d = e.astype('datetime64[D]'); return d.astype(int), (e-d).astype(int)
def known_session(pub, day):
    """s such that the record was public by 09:00 on the day of session s+1."""
    d, t = split(pub); return np.searchsorted(day, d+(t > 9*3600))-1
def half_days(day):
    """13:00 closes: 3 July before a weekday holiday, the day after Thanksgiving, 24 December."""
    o = set()
    for x in day:
        d = E0+dt.timedelta(int(x))
        if (d.month, d.day) in ((7, 3), (12, 24)) or (d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29): o.add(int(x))
    return o
def reaction_session(et, day, half):
    """(session in which the market could first react, before/during/after)."""
    d, t = split(et); s = np.searchsorted(day, d); is_s = day[np.minimum(s, len(day)-1)] == d
    shut = np.where([int(x) in half for x in d], 13*3600, 16*3600); late = is_s & (t >= shut)
    return s+late, np.where(~is_s | late, 'after', np.where(t < 34200, 'before', 'during'))
def month_end(y, m):
    y, m = y+(m-1)//12, (m-1) % 12+1; return dt.date(y+m//12, m % 12+1, 1)-dt.timedelta(1)
def next_quarter(p):
    """Month ends stay month ends; a 52/53-week calendar steps 91 days."""
    d = E0+dt.timedelta(int(p)); return (month_end(d.year, d.month+3)-E0).days if d == month_end(d.year, d.month) else int(p)+91
def last_quarter(x):
    d = E0+dt.timedelta(int(x)); return (month_end(d.year, (d.month-1)//3*3)-E0).days

# ---------------------------------------------------------------- one company at a time, using only what was on record
def releases(g, q):
    """Walk the item 2.02 filings in time order and accept the first per fiscal quarter that looks like the full release:
    not more than 10 days earlier after the quarter's end than a year before (3 days if it has no exhibit), and not after the 10-Q."""
    p, a = q.p.to_numpy(), q.a.to_numpy(); av = dict(zip(p, a)); rel, seen, out = {}, {}, []
    def usual(r, now):
        """Day of the real release of a past quarter: its last 2.02 with an exhibit up to the day after its 10-Q or 10-K."""
        end = min([av[k] for k in p if abs(k-r) <= 10 and av[k] < now], default=r+75)+1
        c = [t for t in seen[r] if t <= end and t < now]; return c[-1] if c else seen[r][0]
    for i, now, x in zip(g.index, g.day, g.x):
        k = p[(a < now) & (p < now)]; e = next_quarter(k.max()) if len(k) else last_quarter(now)
        while next_quarter(e) <= now-12: e = next_quarter(e)
        lag = now-e
        if lag < 3 or lag > 150: continue
        done = next((r for r in rel if abs(e-r) <= 20), None); past = sorted(r for r in seen if e-400 < r < e-20); same = [r for r in past if abs(r-(e-365)) <= 20]
        before = usual(same[0], now) if same else None
        L = before-same[0] if same else np.median([usual(r, now)-r for r in past[-4:]]) if past else None
        ok = done is None and (lag >= L-(10 if x else 3) if L is not None else x and lag >= 12)
        if x: seen.setdefault(next((r for r in seen if abs(e-r) <= 20), e), []).append(now)
        if ok: rel[e] = now; out.append((i, e, now-(before+364) if same else np.nan))
    # expected dates of every later quarter, for the overdue flag: (quarter end, last year's day + 364)
    exp = {next_year(r): usual(r, 10**6)+364 for r in seen}
    return pd.DataFrame(out, columns=['i', 'pe', 'shift']).set_index('i'), exp
def next_year(r):
    d = E0+dt.timedelta(int(r)); return (month_end(d.year+1, d.month)-E0).days if d == month_end(d.year, d.month) else int(r)+364

EXACT = ('edgar_feed_stated_offset', 'filing_header')
CODE = {'auditor_change': '4.01', 'restatement': '4.02', 'impairment': '2.06', 'restructuring': '2.05', 'new_agreement': '1.01', 'delisting_notice': '3.01', 'item_502': '5.02'}
FLAG = ['exec_leaves', 'exec_appointed', *CODE, 'buyback_announced', 'dividend_raised', 'filed_late', 'overdue', 'any_8k', 'has_text']
def company(f, q, day, half, member, priced, asof=None):
    """(release rows, feature rows) of one panel column. asof=s drops every raw record that was not public by session s."""
    f = f.copy(); f['s'] = known_session(f.kd, day)
    if asof is not None: f = f[f.s <= asof]; q = q[q.a <= day[asof]]
    last = len(day)-1 if asof is None else asof
    f = f[f.form == '8-K'].sort_values('kd', kind='stable'); f = f[f.s >= 0]
    if not len(f): return None, None
    f['day'], f['sec'] = split(f.et); f['x'] = f['items'].str.contains('9.01', regex=False) & ~(f.xlen < 8000)      # a full results release runs to 8,000 characters or more
    r, exp = releases(f[f['items'].str.contains('2.02', regex=False)].sort_values('et'), q); R = f.join(r, how='inner')
    R['s0'], R['timing'] = reaction_session(R.et, day, half) if len(R) else ([], [])
    X = {}
    def put(s, k, v=1.0):
        if 0 <= s <= last: X.setdefault(int(s), {})[k] = v
    wd = (f.day+3) % 7; hd = np.array([13*3600 if int(x) in half else 16*3600 for x in f.day])        # 1970-01-01 was a Thursday; 4 = Friday
    late = ((f.sec > 17.5*3600) | ((wd == 4) & (f.sec >= hd))) & f.zb.isin(EXACT) & (f.kb != 'placeholder_acceptance'); heard = {'buy': {}, 'div': {}}
    for t, l in zip(f.itertuples(), late):
        put(t.s, 'any_8k')
        for k, c in CODE.items():
            if c in t.items: put(t.s, k)
        if l: put(t.s, 'filed_late')
        if t.has_text == True: put(t.s, 'has_text')
        if t.leaves == True: put(t.s, 'exec_leaves')
        if t.comes == True: put(t.s, 'exec_appointed')
        for k, name in (('buy', 'buyback_announced'), ('div', 'dividend_raised')):       # the same news is repeated in the next results release
            z = getattr(t, k)
            if isinstance(z, str) and is_new(z, int(day[t.s]), heard[k]): put(t.s, name)
    for t in R.itertuples():
        if np.isfinite(t.shift): put(t.s, 'days_shift', float(t.shift))
    # overdue: five sessions past the expected date, no results 8-K, no 10-Q/10-K, no press-release 8-K that could have carried them
    F202 = f.s[f['items'].str.contains('2.02', regex=False)].to_numpy(); PR = f[f['items'].str.contains('7.01|8.01') & f['items'].str.contains('9.01', regex=False)].s.to_numpy(); Q = q[q.k10]
    for pe, x in exp.items():
        s = np.searchsorted(day, x)+5; a = np.searchsorted(day, x-20)
        if s > last or not priced[s]: continue
        if ((F202 >= a) & (F202 <= s)).any() or ((PR >= s-10) & (PR <= s)).any() or ((abs(Q.p-pe) <= 20) & (Q.a <= day[s])).any(): continue
        put(s, 'overdue')
    # 8-K count: last 90 days minus the same window a year earlier; unknown until the record is 455 days long
    t = np.sort(day[f.s.to_numpy()]); n = lambda z: np.searchsorted(t, z, 'right')
    D = day[:last+1]; c = (n(D)-n(D-90)-n(D-365)+n(D-455)).astype(float); c[D-455 < max(f.day.min(), 12653)] = np.nan       # 12653 = 2004-08-23
    new = np.isfinite(c) & member[:last+1] & np.r_[True, (c[1:] != c[:-1]) | ~member[:last]]
    for s in np.where(new)[0]: put(s, 'n_8k_90d_change', c[s])
    o = pd.DataFrame.from_dict(X, orient='index').reindex(columns=['n_8k_90d_change', 'days_shift', *FLAG]).sort_index()
    return R, o[member[o.index]]

def load():
    c = db(W+'eightk.duckdb', ro=True); f = c.sql("select * replace (coalesce(items,'') as items) from fl").df(); q = c.sql('select * from q').df()
    q['p'] = q.p.to_numpy('datetime64[D]').astype(int); q['a'] = q.a.to_numpy('datetime64[D]').astype(int)
    if not os.path.exists(W+'flags.parquet'): text_flags().reset_index().to_parquet(W+'flags.parquet')
    g = pd.read_parquet(W+'flags.parquet'); g['has_text'] = True; f = f.merge(g, on='acc', how='left')
    for k in ('leaves', 'comes', 'buy', 'div', 'has_text'): f[k] = f[k].astype(object)
    return {n: x for n, x in f.groupby('n')}, {n: x for n, x in q.groupby('n')}, q.iloc[:0]

def build():
    day, sym, mem, ok = panel(); half = half_days(day); F, Q, none = load(); rr, oo = [], []
    for n in F:
        R, o = company(F[n], Q.get(n, none), day, half, mem[:, n], ok[:, n])
        if R is None: continue
        if len(R):
            p10 = Q.get(n, none); p10 = p10.p.to_numpy()
            R['pa'] = [next((x for x in p10 if abs(x-e) <= 10), np.nan) for e in R.pe]; rr.append(R)
        if len(o): o = o.rename_axis('s').reset_index(); o.insert(0, 'n', n); oo.append(o)
    R = pd.concat(rr); R = R[(R.s0 < len(day))]; R = R[mem[R.s0.astype(int), R.n]]; D = lambda x: pd.to_datetime(x, unit='D', errors='coerce')
    R = pd.DataFrame(dict(n=R.n, symbol=R.symbol, s0=R.s0.astype(int), timing=R.timing, accepted_et=R.et, period_end=D(R.pe), period_end_filed=D(R.pa), s=R.s, event_date=R.rd,
        filed_after_event=(R.rd.to_numpy('datetime64[D]') < R.et.to_numpy('datetime64[D]')), time_exact=R.zb.isin(EXACT) & (R.kb != 'placeholder_acceptance'), days_shift=R['shift'], accession=R.acc))
    R = R.sort_values(['n', 'accepted_et']).drop_duplicates(['n', 's0']); R.to_parquet(OUT+'earnings_times.parquet', index=False)
    O = pd.concat(oo, ignore_index=True); O.insert(1, 'symbol', sym[O.n]); O = O.sort_values(['n', 's']); O.to_parquet(OUT+'eightk.parquet', index=False)
    print('releases', len(R), 'feature rows', len(O)); print(O.count())

if __name__ == '__main__':
    {'prep': prep, 'build': build, 'text': lambda: [shard(i) for i in range(int(sys.argv[2]), 112, int(sys.argv[3]))]}[sys.argv[1]]()
