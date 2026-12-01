# Independent replication of registered C2 (PAP v5 s.5 + guard rule 27 Nov 2026), 1 Dec 2026.
# Written from the PAP, 02_c1_september.py (C2 block), 02_match_nport_coupon.py and matchlib.py only.
# Does NOT read or import c2_sep2026_*.py or anything in v2/sep2026_c2/. Writes only into this folder.
# Run: cd /tmp && python -I <this file>
import os as _os
_ROOT=_os.environ.get('THESIS_DATA',_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..','..','..')))  # repo root
import re, sys, os, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, (_ROOT+'/bdc/scripts/lib'))
from matchlib import clean_text   # registered name cleaner (read-only import)

BD = (_ROOT+'/bdc'); V = f'{BD}/v2'; F = f'{BD}/industry_llm/full'
D6 = f'{V}/sep2026_d6'
NP_SEP = (_ROOT+'/raw-sec/edgar-pull/2026-09-30/nport/nport_qe_loans_2026-09-30.csv.gz')
EF = (_ROOT+'/raw-sec/edgar-pull/early-filers-2026-11-08/early_filers_2026-11-08.csv')
OUT = os.path.dirname(os.path.abspath(__file__))
T0, T1, BASE = pd.Timestamp('2026-06-30'), pd.Timestamp('2026-09-30'), pd.Timestamp('2025-09-30')
log = []
def say(s=''): log.append(str(s)); print(s, flush=True)

# ---------- coupon parser: copied rule from the 8 Nov registered script ----------
RX1 = re.compile(r'interest rate\s*(?:of\s*)?[:=]?\s*([0-9]{1,2}(?:\.[0-9]+)?)\s*%', re.I)
RXS = re.compile(r'(?:\b(?:s|l|sofr|libor|prime|p|e|sonia|euribor)\s*\+\s*)([0-9]{1,2}(?:\.[0-9]+)?)\s*%', re.I)
RXP = re.compile(r'([0-9]{1,2}(?:\.[0-9]+)?)\s*%')
def coupon(s):
    if not isinstance(s, str): return np.nan
    m = RX1.search(s)
    if m: return float(m.group(1)) / 100
    sp = [float(x) for x in RXS.findall(s)]
    if not sp: return np.nan
    c = [float(x) for x in RXP.findall(s) if 4 <= float(x) <= 25 and float(x) not in sp]
    return max(c) / 100 if c else np.nan

# ---------- September 2026 N-PORT aggregate, derived columns as in nport_qe_loans.parquet ----------
def load_nport_sep():
    n = pd.read_csv(NP_SEP, dtype={'fair_value_level': str, 'maturity_date': str, 'issuer_name': str, 'issuer_title': str, 'issuer_lei': str})
    n['report_date'] = pd.to_datetime(n.report_date, format='%d-%b-%Y')
    n['maturity'] = pd.to_datetime(n.maturity_date, format='%d-%b-%Y', errors='coerce')
    n['rate'] = np.where(n.annualized_rate > 1, n.annualized_rate / 100, n.annualized_rate)
    n['lvl'] = n.fair_value_level.fillna('NA').astype(str)
    return n

def match_date(pp, n, d):
    """Registered match for one date (same code path as 02_match_nport_coupon.py)."""
    a = pp[pp.ddate == d].copy(); b = n[n.report_date == d].copy()
    b['nm'] = b.issuer_name.fillna('').map(clean_text)
    ua = a.nm[a.nm.str.len() > 0].drop_duplicates().reset_index(drop=True)
    ub = b.nm[b.nm.str.len() > 0].drop_duplicates().reset_index(drop=True)
    vec = TfidfVectorizer(token_pattern=r'(?u)\b[a-z&]{2,}\b', sublinear_tf=True, max_df=0.02).fit(pd.concat([ua, ub]))
    XB = vec.transform(ub).T.tocsr(); cand = []
    for i in range(0, len(ua), 2000):
        S = (vec.transform(ua.iloc[i:i + 2000]) @ XB).tocoo(); k = S.data >= 0.6
        cand.append(pd.DataFrame({'nm': ua.values[i + S.row[k]], 'nm_b': ub.values[S.col[k]], 'cos': S.data[k]}))
    cand = pd.concat(cand, ignore_index=True)
    m = a[['pos_id', 'nm', 'maturity', 'rate2']].rename(columns={'rate2': 'rate'}).merge(cand, on='nm').merge(
        b[['nm', 'maturity', 'rate', 'price_median', 'lvl', 'n_series', 'issuer_name', 'issuer_title']].rename(
            columns={'nm': 'nm_b', 'maturity': 'mat_n', 'rate': 'rate_n'}), on='nm_b')
    gap = (m.maturity - m.mat_n).abs().dt.days; dr = (m.rate - m.rate_n).abs()
    m = m[~(gap > 62) & ~(dr > 0.005)].copy()
    m['verified'] = (gap.reindex(m.index) <= 62) | (dr.reindex(m.index) <= 0.005)
    m['ddate'] = d
    return m

def build_universe(p, pos, sector_col='sector'):
    x = p[['pos_id', 'ddate', 'ok', sector_col]].merge(pos[['pos_id', 'ident', 'maturity', 'rate']], on='pos_id')
    x = x[(x.ddate == T1) & x.ok & x[sector_col].notna() & ~x[sector_col].isin(['it_services', 'tech_other'])].copy()
    miss = x.rate.isna(); x['rate2'] = x.rate.fillna(pd.Series(np.where(miss, x.ident.map(coupon), np.nan), index=x.index))
    x['nm'] = x.ident.map(clean_text)
    return x

# ---------- C2 (follows the C2 block of 02_c1_september.py) ----------
def fund_samples(p, pos):
    d = pd.read_csv(EF, dtype=str); A = {int(x) for x in d[d.reason.str.startswith('A')].cik} | {1803498}
    fye = pos[pos.form.str.startswith('10-K', na=False)].groupby('cik').ddate.agg(lambda s: s.dt.month.mode().iloc[0])
    sepfye = {int(c) for c in fye[fye == 9].index}
    cik = p.cik.astype(int)
    return {'confirmatory': ~cik.isin(A | sepfye), 'all funds': pd.Series(True, index=p.index)}, A, sepfye

def c2_pairs(p, px, sm):
    lab = p.grp.notna() & ~p.grp.isin(['UNKN', 'FUND', 'ITSV', 'DATA', 'HARD'])
    keys = set(p.loc[(p.ddate == BASE) & p.ok & lab, 'pkey'])
    q = p[p.pkey.isin(keys)].join(px, on='pos_id'); q = q[q.mark.between(0, 110)]
    bs = set(q.loc[(q.ddate == BASE) & q.px.notna(), 'pkey']); q = q[q.pkey.isin(bs)]
    x = q[sm.reindex(q.index) & q.ddate.isin([T0, T1])]
    w = x.pivot_table(index='pkey', columns='ddate', values=['mark', 'px'])
    z = pd.DataFrame({'m0': w[('mark', T0)], 'm1': w[('mark', T1)], 'p0': w[('px', T0)], 'p1': w[('px', T1)]}).dropna()
    z['dm'] = z.m1 - z.m0; z['g0'] = z.p0 - z.m0; z['gap'] = z.p1 - z.m0
    z = z.join(x.drop_duplicates('pkey').set_index('pkey')[['grp', 'bid', 'loan', 'cik']])
    x1 = x[x.ddate == T1].drop_duplicates('pkey').set_index('pkey'); z['pos_id_sep'] = x1.pos_id.reindex(z.index)
    x0 = x[x.ddate == T0].drop_duplicates('pkey').set_index('pkey'); z['pos_id_jun'] = x0.pos_id.reindex(z.index)
    z['soft'] = (z.grp == 'SOFT').astype(int)
    return z

def reg(zz, name):
    m = smf.ols('dm~gap*soft', zz).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(zz.bid)[0]})
    b, s = m.params['gap:soft'], m.bse['gap:soft']; p1 = norm.cdf(b / s)
    v = 'SUPPORTS' if (b < 0 and p1 < 0.05) else ('INCONCLUSIVE' if b < 0 else 'COUNTS AGAINST')
    sw = zz[zz.soft == 1]
    say(f'  {name}: n {len(zz)} | software pairs {len(sw)}, loans {sw.loan.nunique()}, borrowers {sw.bid.nunique()} | other pairs {int((zz.soft == 0).sum())} '
        f'| lambda other {m.params.gap:.3f} | dlambda {b:+.3f} (SE {s:.3f}; one-sided p {p1:.3f}; 90% CI {b - 1.645 * s:+.3f}, {b + 1.645 * s:+.3f}) {v}')
    return dict(name=name, n=len(zz), sw=len(sw), loans=sw.loan.nunique(), borrowers=sw.bid.nunique(), lam=m.params.gap, dl=b, se=s, p=p1, verdict=v)

def run(build, nsep):
    say(f'\n================ BUILD {build} ================')
    p = pd.read_parquet(f'{D6}/build{build}/panel.parquet')
    pos = pd.read_parquet(f'{D6}/build{build}/positions.parquet', columns=['pos_id', 'cik', 'ddate', 'form', 'ident', 'maturity', 'rate'])
    assert (p.pos_id.values == pos.pos_id.values).all() or set(p.pos_id) == set(pos.pos_id)
    # labels
    pbf = f'{D6}/buildA_aux/position_borrower.parquet' if build == 'A' else f'{F}/position_borrower.parquet'
    L = pd.read_parquet(f'{F}/labels.parquet')[['bid', 'group']]
    pb = pd.read_parquet(pbf).merge(L, on='bid').merge(p[['pos_id', 'pkey']], on='pos_id').drop_duplicates('pkey').set_index('pkey')
    p['grp'] = p.pkey.map(pb.group); p['bid'] = p.pkey.map(pb.bid)
    # stored matches (dates to Jun 2026) mapped to this build's pos_id
    M = pd.read_parquet(f'{V}/nport_matches_coupon.parquet')
    if build == 'A':
        pm = pd.read_parquet(f'{D6}/buildA_aux/posmap.parquet')
        n0 = len(M); M = M.merge(pm, left_on='pos_id', right_on='pos_id_o', how='inner').drop(columns=['pos_id', 'pos_id_o']).rename(columns={'pos_id_n': 'pos_id'})
        say(f'stored match rows {n0}, mapped to build A {len(M)} (unmapped {n0 - len(M)})')
    # September match
    U = build_universe(p, pos)
    ms = match_date(U, nsep, T1)
    say(f'Sep 2026 universe positions {len(U)}; match rows {len(ms)}; verified L2 rows {int((ms.verified & (ms.lvl == "2")).sum())}; '
        f'positions with verified L2 match {ms[ms.verified & (ms.lvl == "2")].pos_id.nunique()}')
    ms.to_parquet(f'{OUT}/sep2026_matches_build{build}.parquet', index=False)
    allm = pd.concat([M, ms.drop(columns=['issuer_name', 'issuer_title'])], ignore_index=True)
    L2 = allm[allm.verified & (allm.lvl == '2')]
    px = L2.groupby('pos_id').price_median.median().rename('px')
    pxmean = L2.groupby('pos_id').price_median.mean().rename('px')
    samples, A, sepfye = fund_samples(p, pos)
    say(f'list A ciks {len(A)}; Sep FYE ciks {len(sepfye)}: {sorted(sepfye)}')
    res = {}
    for sn, sm in samples.items():
        z = c2_pairs(p, px, sm); zt = z[z.g0.abs() <= 10]
        say(f'[{sn}] pairs with mark+px at both dates {len(z)}; after 10-pt trim {len(zt)}')
        res[(sn, 'registered')] = reg(zt, f'{sn} registered (10-pt trim)')
        drop = zt[zt.gap.abs() > 20]
        res[(sn, 'guard')] = reg(zt[zt.gap.abs() <= 20], f'{sn} guard rule (|G|>20 dropped: {len(drop)})')
        if len(drop):
            nm = pos.set_index('pos_id').ident
            for k, r in drop.iterrows():
                say(f'     dropped pkey {k} cik {r.cik} grp {r.grp} bid {r.bid} mark Jun {r.m0:.2f} Sep {r.m1:.2f} | px Jun {r.p0:.2f} Sep {r.p1:.2f} | G {r.gap:+.2f} | {nm.get(r.pos_id_sep, "?")}')
        # diagnostics
        reg(z, f'{sn} [diag] no trim'); reg(z[z.g0.abs() <= 5], f'{sn} [diag] 5-pt trim')
        same = (z.p1 - z.m1).abs() < 0.01; reg(z[(z.g0.abs() <= 10) & ~same], f'{sn} [diag] identical pairs dropped')
        zm = c2_pairs(p, pxmean, sm); reg(zm[zm.g0.abs() <= 10], f'{sn} [diag] price = MEAN of matches')
        if sn == 'confirmatory' and build == 'A':
            z.to_csv(f'{OUT}/pairs_confirmatory_buildA.csv'); res['z_conf'] = z
        if sn == 'all funds' and build == 'A':
            z.to_csv(f'{OUT}/pairs_allfunds_buildA.csv'); res['z_all'] = z
    res['ms'] = ms; res['L2'] = L2; res['p'] = p; res['pos'] = pos; res['px'] = px; res['U'] = U
    return res

if __name__ == '__main__':
    nsep = load_nport_sep()
    say(f'Sep 2026 N-PORT lines {len(nsep)}; Level 2 lines {(nsep.lvl == "2").sum()}; Level 3 {(nsep.lvl == "3").sum()}; missing level {(nsep.lvl == "NA").sum()}; '
        f'rate==0 lines {(nsep.rate == 0).sum()}; maturity unparsed {nsep.maturity.isna().sum()}')
    RA = run('A', nsep)
    RB = run('B', nsep)
    # ---- sanity checks on build A ----
    say('\n================ SANITY CHECKS (build A) ================')
    ms, L2 = RA['ms'], RA['L2']
    m2 = ms[ms.verified & (ms.lvl == '2')]
    spread = m2.groupby('pos_id').price_median.agg(['min', 'max', 'count']); spread['rng'] = spread['max'] - spread['min']
    say(f'Sep verified-L2 positions with >1 match {int((spread["count"] > 1).sum())}; with match price range >5 pts {int((spread.rng > 5).sum())}; >20 pts {int((spread.rng > 20).sum())}')
    for nm_, z in [('confirmatory', RA['z_conf']), ('all funds', RA['z_all'])]:
        zt = z[z.g0.abs() <= 10]
        # tranche-mismatch screen: large |G|, or |p1-p0|>15 while |m1-m0|<5
        sus = zt[(zt.gap.abs() > 15) | (((zt.p1 - zt.p0).abs() > 15) & ((zt.m1 - zt.m0).abs() < 5))]
        say(f'[{nm_}] suspicious pairs (|G|>15 or N-PORT price jumps >15 while mark moves <5): {len(sus)}')
        idn = RA['pos'].set_index('pos_id').ident
        for k, r in sus.iterrows():
            mm = m2[m2.pos_id == r.pos_id_sep][['nm_b', 'issuer_title', 'mat_n', 'rate_n', 'price_median']].values.tolist()
            say(f'   pkey {k} {r.grp} m0 {r.m0:.2f} m1 {r.m1:.2f} p0 {r.p0:.2f} p1 {r.p1:.2f} | {idn.get(r.pos_id_sep, "?")[:90]} | Sep matches: {mm[:4]}')
        sp = zt[['pos_id_sep']].join(spread, on='pos_id_sep')
        say(f'[{nm_}] trimmed pairs whose Sep match prices span >5 pts: {int((sp.rng > 5).sum())}')
    # unmapped stored matches
    say(f'pairs in build A confirmatory before trim: software {int(RA["z_conf"].soft.sum())}')
    open(f'{OUT}/results_c2_independent_2026-12-01.txt', 'w').write('\n'.join(log) + '\n')
