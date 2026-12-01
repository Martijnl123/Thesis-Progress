# Registered C2 (PAP v5 section 5, OSF 10.17605/OSF.IO/PSZ5D) for 30 Jun -> 30 Sep 2026, the guard-rule version
# (c2-tranche-guard-rule-2026-11-27.md) and the September N-PORT price change on Step 3's traded loans.
# Written 1 Dec 2026 after the Sep 2026 N-PORT pull (EDGAR, filed by 30 Nov 2026) and before any C2 number was seen.
#
#   python3 04_c2_nport_september.py <nport_qe_loans_2026-09-30.csv.gz> <out folder>
#
# What is new here and why (nothing changes the registered statistic, sample or rule):
#  1. The Sep 2026 N-PORT lines are converted to the nport_qe_loans layout with the rules that reproduce every row of
#     v2/nport_qe_loans.parquet (lvl = fair_value_level as text; maturity parsed from maturity_date; rate =
#     annualized_rate / 100 when above 1, else as given).
#  2. The registered match code (02_match_nport_coupon.py: coupon from the description when the field is
#     empty, TF-IDF >= 0.6, maturity <= 62 days or coupon <= 0.5 pp, fund-sector filter) is run for 30 Sep 2026 only,
#     on the September build's positions. Earlier dates keep the stored 8 Nov matches.
#  3. Build A (the build that counts, as for C1) renumbers pos_id, so the stored matches are mapped to it through the
#     content map buildA_aux/posmap.parquet, as the registered Step 3 script does. Build B keeps the June pos_id and
#     needs no map; it is run as a check.
#  4. The C2 block itself is copied from 06_registered_tests/02_c1_september.py without changes, then repeated without pairs with |G| > 20
#     (guard rule, a disclosed addition).
import os as _os
_ROOT=_os.environ.get('THESIS_DATA',_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..','..','..')))  # repo root
import sys, os, re, hashlib, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0,(_ROOT+'/bdc/scripts/lib'))
from matchlib import clean_text
QE_CSV,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
B=(_ROOT+'/bdc'); V=f'{B}/v2'; F=f'{B}/industry_llm/full'; SEP=f'{V}/sep2026_d6'
EF=(_ROOT+'/raw-sec/edgar-pull/early-filers-2026-11-08/early_filers_2026-11-08.csv')
BASE,JUN,SEPT=pd.Timestamp('2025-09-30'),pd.Timestamp('2026-06-30'),pd.Timestamp('2026-09-30')
out=[]
def say(s=''): out.append(str(s)); print(s,flush=True)
sha=lambda f: hashlib.sha256(open(f,'rb').read()).hexdigest()
say('C2 for 30 Jun 2026 -> 30 Sep 2026 (PAP v5 section 5). CONFIRMATORY RUN. Guard-rule version and Step 3 price change added.')
say(f'N-PORT input {os.path.basename(QE_CSV)} sha256 {sha(QE_CSV)}')
# ---------------------------------------------------------------- 1. Sep 2026 N-PORT lines
c=pd.read_csv(QE_CSV,dtype={'fair_value_level':str,'issuer_lei':str})
c['report_date']=pd.to_datetime(c.report_date,format='%d-%b-%Y'); assert (c.report_date==SEPT).all()
c['lvl']=c.fair_value_level.fillna('NA').str.strip(); c['maturity']=pd.to_datetime(c.maturity_date,format='%d-%b-%Y',errors='coerce')
c['rate']=np.where(c.annualized_rate>1,c.annualized_rate/100,c.annualized_rate)
say(f'Sep 2026 N-PORT loan lines {len(c):,}, Level 2 {(c.lvl=="2").sum():,}')
c['nm']=c.issuer_name.fillna('').map(clean_text)
# ---------------------------------------------------------------- 2. registered match rule, 30 Sep 2026 only
RX1=re.compile(r'interest rate\s*(?:of\s*)?[:=]?\s*([0-9]{1,2}(?:\.[0-9]+)?)\s*%',re.I)
RXS=re.compile(r'(?:\b(?:s|l|sofr|libor|prime|p|e|sonia|euribor)\s*\+\s*)([0-9]{1,2}(?:\.[0-9]+)?)\s*%',re.I)
RXP=re.compile(r'([0-9]{1,2}(?:\.[0-9]+)?)\s*%')
def coupon(s):
    if not isinstance(s,str): return np.nan
    m=RX1.search(s)
    if m: return float(m.group(1))/100
    sp=[float(x) for x in RXS.findall(s)]
    if not sp: return np.nan
    cc=[float(x) for x in RXP.findall(s) if 4<=float(x)<=25 and float(x) not in sp]
    return max(cc)/100 if cc else np.nan
def match_sep(a,b):
    a=a.copy(); miss=a.rate.isna(); a['rate2']=a.rate.fillna(pd.Series(np.where(miss,a.ident.map(coupon),np.nan),index=a.index))
    a['nm']=a.ident.map(clean_text)
    ua=a.nm[a.nm.str.len()>0].drop_duplicates().reset_index(drop=True); ub=b.nm[b.nm.str.len()>0].drop_duplicates().reset_index(drop=True)
    vec=TfidfVectorizer(token_pattern=r'(?u)\b[a-z&]{2,}\b',sublinear_tf=True,max_df=0.02).fit(pd.concat([ua,ub]))
    XB=vec.transform(ub).T.tocsr(); cand=[]
    for i in range(0,len(ua),2000):
        S=(vec.transform(ua.iloc[i:i+2000])@XB).tocoo(); k=S.data>=0.6
        cand.append(pd.DataFrame({'nm':ua.values[i+S.row[k]],'nm_b':ub.values[S.col[k]],'cos':S.data[k]}))
    cand=pd.concat(cand,ignore_index=True)
    m=a[['pos_id','nm','maturity','rate2']].rename(columns={'rate2':'rate'}).merge(cand,on='nm').merge(
        b[['nm','maturity','rate','price_median','lvl','n_series']].rename(columns={'nm':'nm_b','maturity':'mat_n','rate':'rate_n'}),on='nm_b')
    gap=(m.maturity-m.mat_n).abs().dt.days; dr=(m.rate-m.rate_n).abs()
    m=m[~(gap>62)&~(dr>0.005)].copy(); m['verified']=(gap.reindex(m.index)<=62)|(dr.reindex(m.index)<=0.005); m['ddate']=SEPT
    return m
def pxmed(M): M=M[M.verified&(M.lvl=='2')]; return M.groupby('pos_id').price_median.median()
# ---------------------------------------------------------------- fund samples (as 02_c1_september.py)
d=pd.read_csv(EF,dtype=str); A={int(x) for x in d[d.reason.str.startswith('A')].cik}|{1803498}
BL={int(x) for x in d[d.reason.str.startswith('B')].cik}-A
L=pd.read_parquet(f'{F}/labels.parquet')[['bid','group']]
MAG=re.compile('magenta',re.I)
RES={}
for build in ['A','B']:
    VD=f'{SEP}/build{build}'
    p=pd.read_parquet(f'{VD}/panel.parquet'); assert p.ddate.max()==SEPT
    pos=pd.read_parquet(f'{VD}/positions.parquet',columns=['pos_id','ident','maturity','rate','cik','ddate','form'])
    PB=f'{SEP}/buildA_aux/position_borrower.parquet' if build=='A' else f'{F}/position_borrower.parquet'
    pb=pd.read_parquet(PB).merge(L,on='bid').merge(p[['pos_id','pkey']],on='pos_id').drop_duplicates('pkey').set_index('pkey')
    p['grp']=p.pkey.map(pb.group); p['bid']=p.pkey.map(pb.bid)
    p=p.merge(pos[['pos_id','ident']],on='pos_id',how='left')
    # stored matches (dates to June 2026), mapped to this build's pos_id
    M0=pd.read_parquet(f'{V}/nport_matches_coupon.parquet'); assert M0.ddate.max()<=JUN
    MA0=pd.read_parquet(f'{V}/nport_matches_all_2026-11-17.parquet'); assert MA0.ddate.max()<=JUN
    if build=='A':
        pm=pd.read_parquet(f'{SEP}/buildA_aux/posmap.parquet').set_index('pos_id_o').pos_id_n
        n0=len(M0); M0=M0[M0.pos_id.isin(pm.index)].copy(); M0['pos_id']=M0.pos_id.map(pm); MA0=MA0[MA0.pos_id.isin(pm.index)].copy(); MA0['pos_id']=MA0.pos_id.map(pm)
        say(f'\n[build {build}] stored match rows without a content match in this build: {n0-len(M0)} of {n0}')
    else: say(f'\n[build {build}] pos_id equal to the June panel; no map needed')
    # Sep 2026 match: registered universe (fund-sector filter on panel.sector, as on 8 Nov) and all clean positions (17 Nov, Step 3)
    a=p[(p.ddate==SEPT)&p.ok].merge(pos[['pos_id','maturity','rate']],on='pos_id',how='left')
    b=c.copy()
    Ms=match_sep(a[a.sector.notna()&~a.sector.isin(['it_services','tech_other'])],b); Mas=match_sep(a,b)
    say(f'  Sep 2026 clean positions {len(a):,}; verified Level 2 matches: registered universe {Ms[Ms.verified&(Ms.lvl=="2")].pos_id.nunique():,} positions, all positions {Mas[Mas.verified&(Mas.lvl=="2")].pos_id.nunique():,}')
    if build=='A':
        Ms.to_parquet(f'{OUT}/nport_matches_coupon_sep2026_buildA.parquet',index=False); Mas.to_parquet(f'{OUT}/nport_matches_all_sep2026_buildA.parquet',index=False)
    px=pd.concat([pxmed(M0),pxmed(Ms)]).rename('px'); assert px.index.is_unique
    # ------------------------------------------------------------ registered C2 block (copied from 02_c1_september.py)
    cik=p.cik.astype(int)
    fyep=pos[pos.form.str.startswith('10-K',na=False)].groupby('cik').ddate.agg(lambda s:s.dt.month.mode().iloc[0]); sepfye={int(x) for x in fyep[fyep==9].index}
    samples={'confirmatory (not list A, no Sep FYE)':~cik.isin(A|sepfye),'all funds':pd.Series(True,index=p.index),
             'confirmatory + Blackstone Private Credit Fund':~cik.isin((A-{1803498})|sepfye),'confirmatory without list B':~cik.isin(A|BL|sepfye)}
    lab=p.grp.notna()&~p.grp.isin(['UNKN','FUND','ITSV','DATA','HARD'])
    keys=set(p.loc[(p.ddate==BASE)&p.ok&lab,'pkey'])
    q=p[p.pkey.isin(keys)].join(px,on='pos_id'); q=q[q.mark.between(0,110)]
    bs=set(q.loc[(q.ddate==BASE)&q.px.notna(),'pkey']); q=q[q.pkey.isin(bs)]
    say(f'  match set fixed at Sep 2025: {len(bs):,} positions ({q[(q.ddate==BASE)].grp.eq("SOFT").sum()} software)')
    for sn,sm in samples.items():
        x=q[sm.reindex(q.index)&q.ddate.isin([JUN,SEPT])]
        w=x.pivot_table(index='pkey',columns='ddate',values=['mark','px'])
        z=pd.DataFrame({'dm':w[('mark',SEPT)]-w[('mark',JUN)],'g0':w[('px',JUN)]-w[('mark',JUN)],'gap':w[('px',SEPT)]-w[('mark',JUN)],'same':(w[('px',SEPT)]-w[('mark',SEPT)]).abs()<0.01}).dropna()
        z=z.join(x.drop_duplicates('pkey').set_index('pkey')[['grp','bid','loan','ident','cik']]); z['soft']=(z.grp=='SOFT').astype(int)
        # coverage: positions held with a June price (mark and price at June) that also have both at September
        jun=x[(x.ddate==JUN)&x.px.notna()].drop_duplicates('pkey').set_index('pkey')
        jsw=jun.grp.eq('SOFT'); cov_sw=z[z.soft==1].index.isin(jun.index).sum()/max(jsw.sum(),1)
        say(f'  [{sn}] June match set with a price: {len(jun)} positions ({int(jsw.sum())} software, {jun[jsw].loan.nunique()} software loans); '
            f'priced at both dates: {len(z)} ({int(z.soft.sum())} software, {z[z.soft==1].loan.nunique()} software loans, {z[z.soft==1].bid.nunique()} borrowers); software coverage {cov_sw:.1%}')
        for tn,zz in [('10-point trim (registered)',z[z.g0.abs()<=10]),('identical pairs dropped',z[(z.g0.abs()<=10)&~z.same]),('5-point trim',z[z.g0.abs()<=5]),('no trim',z),
                      ('GUARD RULE: 10-point trim, |G|<=20',z[(z.g0.abs()<=10)&(z.gap.abs()<=20)])]:
            if zz.soft.sum()<10: say(f'    [{tn}]: too few software pairs ({int(zz.soft.sum())})'); continue
            m=smf.ols('dm~gap*soft',zz).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(zz.bid)[0]})
            bb,s=m.params['gap:soft'],m.bse['gap:soft']; p1=norm.cdf(bb/s)
            verdict='SUPPORTS' if (bb<0 and p1<0.05) else ('INCONCLUSIVE' if bb<0 else 'COUNTS AGAINST')
            say(f'    [{tn}]: software pairs {int(zz.soft.sum())} ({zz[zz.soft==1].bid.nunique()} borrowers, {zz[zz.soft==1].loan.nunique()} loans), other {int((1-zz.soft).sum())} | lambda other {m.params.gap:.2f} (SE {m.bse.gap:.2f}) | lambda software {m.params.gap+bb:.2f} | dlambda {bb:+.3f} (SE {s:.3f}; one-sided p {p1:.3f}; 90% CI {bb-1.645*s:+.2f}, {bb+1.645*s:+.2f}) {verdict}')
            RES[(build,sn,tn)]=dict(dl=bb,se=s,p=p1,v=verdict,nsw=int(zz.soft.sum()),nb=zz[zz.soft==1].bid.nunique(),nl=zz[zz.soft==1].loan.nunique(),n=len(zz),lam=m.params.gap,cov=cov_sw)
        t=z[z.g0.abs()<=10]; dr=t[t.gap.abs()>20]
        say(f'    guard rule drops {len(dr)} pairs ({int(dr.soft.sum())} software):')
        for k,r in dr.sort_values('gap').iterrows(): say(f'      {"SOFT" if r.soft else r.grp:5s} G {r.gap:+7.2f} dm {r.dm:+7.2f} mark_jun {r.dm*0+w.loc[k,("mark",JUN)]:6.2f} px_jun {w.loc[k,("px",JUN)]:6.2f} px_sep {w.loc[k,("px",SEPT)]:6.2f} | {str(r.ident)[:90]}')
        mg=t[t.ident.fillna('').str.contains(MAG)]
        say(f'    Magenta Security pairs in the trimmed sample: {len(mg)}'+('' if mg.empty else ' (G '+', '.join(f'{g:+.1f}' for g in mg.gap)+')'))
        if sn.startswith('confirmatory (not'):
            ts=t[t.soft==1]; to=t[t.soft==0]
            say(f'    descriptive, trimmed pairs: mean G software {ts.gap.mean():+.2f}, other {to.gap.mean():+.2f}; mean dMark software {ts.dm.mean():+.2f}, other {to.dm.mean():+.2f}; '
                f'mean price change software {(ts.gap+ts.g0).mean():+.2f}, other {(to.gap+to.g0).mean():+.2f}; mark = price within 0.01 at Sep: software {ts.same.mean():.0%}, other {to.same.mean():.0%}')
    # ------------------------------------------------------------ Step 3: N-PORT price change on the traded loans
    CLS=f'{V}/step3_classes_2026-11-17.parquet'; assert sha(CLS)=='b68346d65f2ee22bd0968835287683e3502829ef55244d97c06ec5ffdb552754'
    CL=pd.read_parquet(CLS)
    if build=='A': CL=CL[CL.pos_id.isin(pm.index)].copy(); CL['pos_id']=CL.pos_id.map(pm)
    bb_=p[p.ddate==BASE].set_index('pos_id'); chk=bb_.reindex(CL.pos_id)
    same=(chk.cik.values.astype(int)==CL.cik.values.astype(int))&np.isclose(chk.mark.values,CL.mark.values)&np.isclose(chk.principal.values,CL.principal.values); assert same.all()
    CL['pk']=chk.pkey.values
    pxa=pd.concat([pxmed(MA0),pxmed(Mas)]).rename('px'); assert pxa.index.is_unique
    fz=p[p.pkey.isin(set(CL.pk))]; fz=fz[(fz.ddate<=BASE)&fz.ok|(fz.ddate>BASE)&fz.mark.between(0,110)&(fz.principal>=250e3)].join(pxa,on='pos_id')
    w=fz.pivot_table(index='pkey',columns='ddate',values=['mark','px'])
    s=CL.set_index('pk'); s['dSep']=(w[('mark',SEPT)]-w[('mark',JUN)]).reindex(s.index); s['dPx']=(w[('px',SEPT)]-w[('px',JUN)]).reindex(s.index)
    s['clu']='b'+s.bid.astype(str); s['cik']=s.cik.astype(int)
    fyeJ=pos[pos.form.str.startswith('10-K',na=False)&(pos.ddate<=JUN)].groupby('cik').ddate.agg(lambda x_:x_.dt.month.mode().iloc[0]); sfye={int(x_) for x_ in fyeJ[fyeJ==9].index}
    s['dJun']=(w[('mark',JUN)]-w[('mark',BASE)]).reindex(s.index)
    june_funds=set(s.dropna(subset=['dJun']).loc[lambda x_:x_.cls.isin(['traded','private']),'cik']); sep_funds=set(p.loc[p.ddate==SEPT,'cik'].astype(int))
    S3={'registered sample':june_funds&sep_funds,'76 confirmatory funds':(june_funds&sep_funds)-A-sfye}
    say(f'  Step 3 traded loans, N-PORT price change 30 Jun -> 30 Sep 2026 (matches on all clean positions, as for the classes); software vs other traded loans, fund FE, borrower-clustered:')
    for sn,fs in S3.items():
        for y in ['dSep','dPx']:
            z=s[(s.cls=='traded')&s.cik.isin(fs)].dropna(subset=['dSep','dPx'] if y=='dPx' else ['dSep'])
            r=smf.ols(f'{y} ~ sw + C(cik)',z).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(z.clu)[0]})
            say(f'    [{sn}] {"price" if y=="dPx" else "mark "} {r.params.sw:+.2f} (SE {r.bse.sw:.2f}); n {len(z)}, software {int(z.sw.sum())}'+(' (positions priced at both dates)' if y=='dPx' else ' (registered Q sample)'))
            RES[(build,'S3',sn,y)]=dict(b=r.params.sw,se=r.bse.sw,n=len(z),nsw=int(z.sw.sum()))
        z=s[(s.cls=='traded')&s.cik.isin(fs)].dropna(subset=['dSep','dPx'])
        r=smf.ols('dSep ~ sw + C(cik)',z).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(z.clu)[0]})
        say(f'    [{sn}] mark on the same priced positions {r.params.sw:+.2f} (SE {r.bse.sw:.2f}); raw means software: mark {z[z.sw==1].dSep.mean():+.2f}, price {z[z.sw==1].dPx.mean():+.2f}; other: mark {z[z.sw==0].dSep.mean():+.2f}, price {z[z.sw==0].dPx.mean():+.2f}')
        RES[(build,'S3',sn,'dSepPriced')]=dict(b=r.params.sw,se=r.bse.sw)
open(f'{OUT}/results_c2_sep2026_2026-12-01.txt','w').write('\n'.join(out)+'\n')
pd.DataFrame([dict(key='|'.join(map(str,k)),**v) for k,v in RES.items()]).to_csv(f'{OUT}/results_c2_sep2026_2026-12-01.csv',index=False)
