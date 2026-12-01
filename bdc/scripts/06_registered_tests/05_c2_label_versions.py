# C2 with the funds' own labels and with both labels agreeing (PAP v5 section 5: "the fund-label and agreement versions are in
# the same table"). The registered script 02_c1_september.py computed C2 on model labels only; these two rows follow the plan's text.
# Same sample, match and code as 04_c2_nport_september.py (build A); label definitions copied from 02_c1_september.py.
#   python3 05_c2_label_versions.py <folder with nport_matches_coupon_sep2026_buildA.parquet>
import os as _os
_ROOT=_os.environ.get('THESIS_DATA',_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..','..','..')))  # repo root
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import norm
D=sys.argv[1]; B=(_ROOT+'/bdc'); V=f'{B}/v2'; F=f'{B}/industry_llm/full'; SEP=f'{V}/sep2026_d6'
EF=(_ROOT+'/raw-sec/edgar-pull/early-filers-2026-11-08/early_filers_2026-11-08.csv')
BASE,JUN,SEPT=pd.Timestamp('2025-09-30'),pd.Timestamp('2026-06-30'),pd.Timestamp('2026-09-30')
p=pd.read_parquet(f'{SEP}/buildA/panel.parquet')
_fl=pd.read_parquet(f'{V}/fund_label_pre_2026-11-16.parquet').set_index('pkey')
_old=pd.read_parquet(f'{SEP}/buildA_aux/oldpanel_map.parquet',columns=['pos_id','pkey']).set_index('pos_id').pkey
_o=p.pos_id.map(_old); _ns=_o.map(_fl.sector_pre)
_t=pd.DataFrame({'pkey':p.pkey,'d':p.ddate,'s':_ns,'o':_o}).dropna(subset=['o']).sort_values('d').drop_duplicates('pkey',keep='last').set_index('pkey')
p['sector']=p.pkey.map(_t.s)
L=pd.read_parquet(f'{F}/labels.parquet')[['bid','group']]
pb=pd.read_parquet(f'{SEP}/buildA_aux/position_borrower.parquet').merge(L,on='bid').merge(p[['pos_id','pkey']],on='pos_id').drop_duplicates('pkey').set_index('pkey')
p['grp']=p.pkey.map(pb.group); p['bid']=p.pkey.map(pb.bid)
d=pd.read_csv(EF,dtype=str); A={int(x) for x in d[d.reason.str.startswith('A')].cik}|{1803498}
pos=pd.read_parquet(f'{SEP}/buildA/positions.parquet',columns=['cik','ddate','form'])
fye=pos[pos.form.str.startswith('10-K',na=False)].groupby('cik').ddate.agg(lambda s:s.dt.month.mode().iloc[0]); sepfye={int(c) for c in fye[fye==9].index}
cik=p.cik.astype(int); samples={'confirmatory':~cik.isin(A|sepfye),'all funds':pd.Series(True,index=p.index)}
labels={'model labels':(p.grp.notna()&~p.grp.isin(['UNKN','FUND','ITSV','DATA','HARD']),p.grp=='SOFT'),
        'fund labels':(p.sector.notna()&~p.sector.isin(['it_services','tech_other']),p.sector=='software')}
labels['both labels agree']=(labels['model labels'][0]&labels['fund labels'][0]&(labels['model labels'][1]==labels['fund labels'][1]),p.grp=='SOFT')
pm=pd.read_parquet(f'{SEP}/buildA_aux/posmap.parquet').set_index('pos_id_o').pos_id_n
M0=pd.read_parquet(f'{V}/nport_matches_coupon.parquet'); M0=M0[M0.pos_id.isin(pm.index)].copy(); M0['pos_id']=M0.pos_id.map(pm)
Ms=pd.read_parquet(f'{D}/nport_matches_coupon_sep2026_buildA.parquet')
pxm=lambda M: M[M.verified&(M.lvl=='2')].groupby('pos_id').price_median.median()
px=pd.concat([pxm(M0),pxm(Ms)]).rename('px')
out=[]
for ln,(lab,sw) in labels.items():
    p['sw']=sw.astype(int)
    keys=set(p.loc[(p.ddate==BASE)&p.ok&lab,'pkey'])
    q=p[p.pkey.isin(keys)].join(px,on='pos_id'); q=q[q.mark.between(0,110)]
    bs=set(q.loc[(q.ddate==BASE)&q.px.notna(),'pkey']); q=q[q.pkey.isin(bs)]
    for sn,sm in samples.items():
        x=q[sm.reindex(q.index)&q.ddate.isin([JUN,SEPT])]
        w=x.pivot_table(index='pkey',columns='ddate',values=['mark','px'])
        z=pd.DataFrame({'dm':w[('mark',SEPT)]-w[('mark',JUN)],'g0':w[('px',JUN)]-w[('mark',JUN)],'gap':w[('px',SEPT)]-w[('mark',JUN)]}).dropna()
        z=z.join(x.drop_duplicates('pkey').set_index('pkey')[['sw','bid','loan']]).rename(columns={'sw':'soft'})
        z['bid']=z.bid.fillna(-1)
        zz=z[z.g0.abs()<=10]
        m=smf.ols('dm~gap*soft',zz).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(zz.bid)[0]})
        b,s=m.params['gap:soft'],m.bse['gap:soft']; p1=norm.cdf(b/s)
        v='SUPPORTS' if (b<0 and p1<0.05) else ('INCONCLUSIVE' if b<0 else 'COUNTS AGAINST')
        out.append(f'[{ln}] {sn}, 10-point trim: software pairs {int(zz.soft.sum())} ({zz[zz.soft==1].loan.nunique()} loans), other {int((1-zz.soft).sum())} | lambda other {m.params.gap:.2f} | dlambda {b:+.3f} (SE {s:.3f}; one-sided p {p1:.3f}) {v}')
        print(out[-1],flush=True)
open(f'{D}/results_c2_sep2026_labels_2026-12-01.txt','w').write('\n'.join(out)+'\n')
