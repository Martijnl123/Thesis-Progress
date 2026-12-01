# Extra diagnostics on the build A pairs written by c2_indep.py (exploratory only). Run: cd /tmp && python -I <this file>
import os as _os
_ROOT=_os.environ.get('THESIS_DATA',_os.path.abspath(_os.path.join(_os.path.dirname(__file__),'..','..','..')))  # repo root
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import norm
OUT = os.path.dirname(os.path.abspath(__file__)); log = []
def say(s=''): log.append(str(s)); print(s, flush=True)
def fit(zz):
    m = smf.ols('dm~gap*soft', zz).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(zz.bid)[0]})
    b, s = m.params['gap:soft'], m.bse['gap:soft']; return b, s, norm.cdf(b / s)
P = pd.read_parquet((_ROOT+'/bdc/v2/sep2026_d6/buildA/panel.parquet'), columns=['loan', 'cik', 'ddate', 'pkey'])
ms = pd.read_parquet(f'{OUT}/sep2026_matches_buildA.parquet'); ms = ms[ms.verified & (ms.lvl == '2')]
rng = ms.groupby('pos_id').price_median.agg(lambda s: s.max() - s.min())
for nm in ['confirmatory', 'allfunds']:
    z = pd.read_csv(f'{OUT}/pairs_{nm}_buildA.csv', index_col=0); zt = z[z.g0.abs() <= 10].copy()
    say(f'\n[{nm}] registered: dlambda {fit(zt)[0]:+.3f} (SE {fit(zt)[1]:.3f}, p {fit(zt)[2]:.3f})')
    # leave one borrower out
    lo = {b: fit(zt[zt.bid != b]) for b in zt.bid.unique()}
    d = pd.Series({b: v[0] for b, v in lo.items()}); pv = pd.Series({b: v[2] for b, v in lo.items()})
    say(f'  leave-one-borrower-out dlambda range {d.min():+.3f} .. {d.max():+.3f}; one-sided p range {pv.min():.3f} .. {pv.max():.3f}; '
        f'borrowers whose removal gives p<0.05: {list(pv[pv < 0.05].index.astype(int))}; removal gives dlambda>=0: {list(d[d >= 0].index.astype(int))}')
    for b in d.sort_values().index[:3].tolist() + d.sort_values().index[-3:].tolist():
        say(f'    drop bid {int(b)}: dlambda {d[b]:+.3f} p {pv[b]:.3f} (pairs {int((zt.bid == b).sum())}, software {int(zt[zt.bid == b].soft.sum())})')
    # drop pairs whose Sep matches span > 5 points (possible tranche mixing in the median)
    zt['rng'] = zt.pos_id_sep.map(rng)
    for thr in [5, 10]:
        k = zt[~(zt.rng > thr)]; b, s, p = fit(k)
        say(f'  drop pairs whose Sep L2 match prices span >{thr} pts ({int((zt.rng > thr).sum())} pairs, {int(zt[zt.rng > thr].soft.sum())} software): dlambda {b:+.3f} (SE {s:.3f}, p {p:.3f})')
    # software loan counts
    say(f'  distinct software loans in trimmed pairs {zt[zt.soft == 1].loan.nunique()}; untrimmed {z[z.soft == 1].loan.nunique()}; software pairs {int(zt.soft.sum())}')
# is panel.loan a cross-fund id?
x = P[P.ddate == '2026-09-30'].groupby('loan').cik.nunique()
say(f'\npanel.loan ids at Sep 2026 held by >1 fund: {(x > 1).mean():.1%} -> loan is a cross-fund loan id' if (x > 1).any() else '\npanel.loan is fund-specific')
open(f'{OUT}/results_c2_sensitivity_2026-12-01.txt', 'w').write('\n'.join(log) + '\n')
