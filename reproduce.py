# H. Hamam | MIT | Kiva overlap analysis
import os, json, hashlib, zipfile, time
from pathlib import Path
import numpy as np, pandas as pd
print('numpy', np.__version__, '| pandas', pd.__version__)
OUT = Path('kiva_results'); OUT.mkdir(exist_ok=True)
RES = {}
cands = [Path(os.environ.get('KIVA_PATH', 'kiva_loans.csv')), Path('kiva_loans.csv'), Path('kiva.zip')]
src = next((p for p in cands if p.exists()), None)
assert src is not None, 'Place kiva_loans.csv or kiva.zip in the working directory, or set KIVA_PATH.'
cols = ['id','sector','posted_time','funded_time','loan_amount','term_in_months','repayment_interval','borrower_genders']
t0 = time.time()
if src.suffix == '.zip':
    with zipfile.ZipFile(src) as z:
        raw = z.read('kiva_loans.csv')
    sha = hashlib.sha256(raw).hexdigest()
    import io; d = pd.read_csv(io.BytesIO(raw), usecols=cols); del raw
else:
    h = hashlib.sha256()
    with open(src, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    sha = h.hexdigest()
    d = pd.read_csv(src, usecols=cols)
print('SHA256 of kiva_loans.csv:', sha)
print('Expected               : b20efc20de600b27608d69fe07e728b00a075c3db29849e146b717098f778d92')
print(f'Loaded {len(d):,} rows in {time.time()-t0:.0f} s')
RES['sha256'] = sha; RES['rows'] = len(d)
assert sha=='b20efc20de600b27608d69fe07e728b00a075c3db29849e146b717098f778d92', 'Input differs from study file.'

assert d.id.is_unique
s = pd.to_datetime(d.posted_time, utc=True, errors='coerce', format='mixed')
e = pd.to_datetime(d.funded_time, utc=True, errors='coerce', format='mixed')
keep = (e >= s) & d.sector.notna()
print(f'Rows {len(d):,} | missing funding time {int(e.isna().sum()):,} | retained {int(keep.sum()):,}')
print('Posting dates from', s.min(), 'to', s.max())
RES.update(missing_funded=int(e.isna().sum()), retained=int(keep.sum()))
d = d[keep].copy()
d['s'] = s[keep].dt.floor('D')
d['D'] = (e[keep].dt.floor('D') - d.s).dt.days
d['m'] = d.s.dt.tz_localize(None).dt.to_period('M').astype(str)
d = d.sort_values(['sector','s','id']).reset_index(drop=True)
sectors = list(d.groupby('sector', sort=False).indices.values())
S = d.s.to_numpy(dtype='datetime64[D]').astype(int)
D = d.D.to_numpy()
print('Sectors', d.sector.nunique(), '| longest duration (days)', int(D.max()))

def overlap(D):
    """All counts for a vector of durations, holding the posting calendar fixed."""
    A, Am, N, W7, W14, W30 = np.zeros((6, len(D)), dtype=int)
    for i in sectors:
        t = S[i]; u = t + D[i]
        a = t.searchsorted(t, 'right')
        A[i] = a - np.sort(u).searchsorted(t, 'left') - 1
        Am[i] = A[i] - (a - t.searchsorted(t) - 1)
        N[i] = t.searchsorted(u, 'right') - a
        for w, W in [(7, W7), (14, W14), (30, W30)]:
            W[i] = t.searchsorted(t) - t.searchsorted(t - w)
    return dict(K=A + N, A=A, Am=Am, N=N, W7=W7, W14=W14, W30=W30)

def outcome(D):
    return np.log1p(np.where(D == 0, .5, D))

x = overlap(D); Y = outcome(D)
rng = np.random.default_rng(18122026)
for j in rng.choice(len(D), 100, replace=False):      # direct enumeration check
    i = next(i for i in sectors if i[0] <= j <= i[-1])
    assert x['K'][j] == np.sum((S[i] <= S[j] + D[j]) & (S[i] + D[i] >= S[j])) - 1
print('Overlap counts verified against direct enumeration for 100 random loans.')

mask = ((d.m >= '2014-04') & (d.m <= '2017-04')).to_numpy()
idx = np.flatnonzero(mask)
g = pd.factorize(pd.MultiIndex.from_frame(d.loc[mask, ['sector','m']]))[0]
ncell = np.bincount(g)
def within(v):
    y = np.asarray(v, dtype=float)[idx]
    return y - (np.bincount(g, weights=y) / ncell)[g]
def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
print(f'Focal loans {len(idx):,} | cells {len(ncell)} | same-day {int((D[idx]==0).sum()):,} | mean days {D[idx].mean():.3f}')
RES.update(focal=len(idx), cells=len(ncell), same_day=int((D[idx]==0).sum()), mean_days=float(D[idx].mean()))
Xadj = np.column_stack([within(np.log1p(d.loan_amount)), within(np.log1p(d.term_in_months))] +
                       [within(c) for _, c in pd.get_dummies(d.repayment_interval, drop_first=True).items()])
def resid(y): return y - Xadj @ np.linalg.lstsq(Xadj, y, rcond=None)[0]
rY = resid(within(Y))
tab = {}
for k, v in x.items():
    tab[k] = dict(mean=float(v[idx].mean()), raw=corr(Y[idx], v[idx]), within=corr(within(Y), within(v)),
                  adjusted=corr(rY, resid(within(v))))
T1 = pd.DataFrame(tab).T; print(T1.round(4).to_string())
RES['table1'] = tab
RES['share_future'] = float(x['N'][idx].sum() / x['K'][idx].sum())
pos = idx[D[idx] > 0]
RES['no_same_day'] = dict(K=corr(Y[pos], x['K'][pos]), A=corr(Y[pos], x['A'][pos]))
print('Share of counted rivals that start after the focal posting date:', round(RES['share_future'], 4))
print('Raw r without same-day loans:', {k: round(v, 4) for k, v in RES['no_same_day'].items()})
# How overlap grows with duration: within-cell slope of K on D, against the local arrival rate
dK, dD = within(x['K']), within(D)
slope = float(dK @ dD / (dD @ dD))
days_in_cell = pd.PeriodIndex(d.m[mask], freq='M').days_in_month.to_numpy()
rate = float(np.mean(ncell[g] / days_in_cell))
RES.update(slope_K_on_D=slope, mean_local_arrivals_per_day=rate)
print(f'Within-cell slope of K on D: {slope:.1f} rivals per extra day | mean same-sector postings per day in the focal cell: {rate:.1f}')

allg = pd.factorize(pd.MultiIndex.from_frame(d[['sector','m']]))[0]
assert np.all(np.diff(allg) >= 0)
def permuted():
    return D[np.lexsort((rng.random(len(D)), allg))]
rows = []
for r in range(20):
    ds = permuted(); z = overlap(ds); yy = within(outcome(ds))
    rows.append([corr(yy, within(z[k])) for k in ['K','A','N','W30']])
    print(f'draw {r+1:2d}/20  within r: K {rows[-1][0]:.5f}  A {rows[-1][1]:+.5f}  N {rows[-1][2]:.5f}')
perms = pd.DataFrame(rows, columns=['K','A','N','W30']); perms.to_csv(OUT/'permutations.csv', index=False)
print(perms.agg(['mean','min','max']).round(5).to_string())
RES['permutation'] = perms.agg(['mean','min','max']).to_dict()

G = np.zeros((6, 6)); b = np.zeros(6)
for f, z, p, w in [(0, 0, .5, .5), (1, 0, .1, .25), (0, 1, .9, .25)]:
    for dur, t in [(1, 1 - p), (9, p)]:
        a = np.array([1, f, z, 0, 0, 0]); h = np.roll(a, 3); mu = dur + 6; u = a + h * mu
        G += t * w * (np.outer(u, u) + mu * np.outer(h, h)); b += t * w * u * np.log1p(dur)
coef = np.linalg.solve(G, b)
def bslope(p): return np.log(5) * 8 * p * (1 - p) / (7 + 8 * p + 64 * p * (1 - p))
assert np.allclose(coef[3:], [bslope(.5), bslope(.1) - bslope(.5), bslope(.9) - bslope(.5)])
print('Slopes b(0.5), b(0.1), b(0.9):', [round(float(bslope(p)), 6) for p in (.5, .1, .9)])
print('Population coefficients on 1, F, Z, K, FK, ZK:', np.round(coef, 6))
RES['counterexample'] = dict(slopes=[float(bslope(p)) for p in (.5, .1, .9)], coef=coef.tolist())
probs=np.array([.5,.1,.9])
covDK=64*probs*(1-probs)
assert np.allclose(covDK,[16,5.76,5.76])
RES['counterexample']['cov_DK_by_type']=covDK.tolist()
print('Cov(D,K) within each type:',covDK)

gen = d.borrower_genders.fillna('')
toks = gen.str.replace(' ', '').str.split(',')
nb = toks.str.len().where(gen != '', 0).to_numpy()
female = np.array([all(t == 'female' for t in tk) if n else False for tk, n in zip(toks, nb)], dtype=float)
ok = (nb[idx] > 0)
print('Focal loans without recorded borrower gender (excluded from regressions):', int((~ok).sum()))
ridx = idx[ok]; gr = pd.factorize(g[ok])[0]; nr = np.bincount(gr)
def wr(v):
    v = np.asarray(v, dtype=float); return v - (np.bincount(gr, weights=v) / nr)[gr]
names = ['LnLoanAmount','LnLoanTerm','IrregularRepayment','Group','Female']
C0 = np.column_stack([np.log1p(d.loan_amount.to_numpy()), np.log1p(d.term_in_months.to_numpy()),
                      (d.repayment_interval == 'irregular').to_numpy(float), (nb > 1).astype(float), female])
def fit(Yv, Xc, M=None, interact=False):
    """Within-cell OLS with cell-clustered standard errors."""
    Xc = Xc - Xc.mean(0)
    colsX = [Xc]
    if M is not None:
        m = (M - M.mean()) / 1000.0; colsX.append(m[:, None])
        if interact: colsX.append(Xc * m[:, None])
    X = np.column_stack(colsX); Xw = np.column_stack([wr(X[:, j]) for j in range(X.shape[1])]); yw = wr(Yv)
    XtXi = np.linalg.inv(Xw.T @ Xw); beta = XtXi @ (Xw.T @ yw); u = yw - Xw @ beta
    sc = np.column_stack([np.bincount(gr, weights=Xw[:, j] * u) for j in range(X.shape[1])])
    V = XtXi @ (sc.T @ sc) @ XtXi * (len(nr) / (len(nr) - 1))
    r2 = 1 - (u @ u) / (yw @ yw)
    sdm = float(M.std() / 1000.0) if M is not None else None
    return beta, np.sqrt(np.diag(V)), r2, sdm
def run_models(Yv, meas, controls=C0):
    Xc = controls[ridx]; out = {}
    b0, s0, r0, _ = fit(Yv, Xc)
    out['base'] = dict(beta=dict(zip(names, b0.tolist())), se=dict(zip(names, s0.tolist())), r2=float(r0))
    for k in ['K','A','Am','W30']:
        M = meas[k][ridx].astype(float)
        b1, s1, r1, sd = fit(Yv, Xc, M)
        b2, s2, r2, _ = fit(Yv, Xc, M, True)
        out[k] = dict(main=dict(zip(names, b1[:5].tolist())), ratio=dict(zip(names, (b1[:5] / b0).tolist())),
                      coefM=float(b1[5]), r2_main=float(r1), r2_int=float(r2), sdM=sd,
                      inter=dict(zip(names, b2[6:].tolist())), inter_se=dict(zip(names, s2[6:].tolist())),
                      inter_per_sd=dict(zip(names, (b2[6:] * sd).tolist())),
                      base_int_model=dict(zip(names, b2[:5].tolist())))
    return out
reg = run_models(Y[ridx], x)
RES['regressions'] = reg; RES['reg_n'] = int(len(ridx)); RES['reg_excluded'] = int((~ok).sum())
print(f'Regression sample {len(ridx):,} loans, {len(nr)} cells; within R2 of controls only: {reg["base"]["r2"]:.3f}\n')
print('Coefficient after adding the measure, divided by coefficient before (1 = unchanged):')
print(pd.DataFrame({k: reg[k]['ratio'] for k in ['K','A','Am','W30']}).round(3).to_string())
print('\nWithin R2 with the measure added:', {k: round(reg[k]['r2_main'], 3) for k in ['K','A','Am','W30']})
print('\nChange in each attribute slope per 1 SD of the measure (interaction x SD):')
print(pd.DataFrame({k: reg[k]['inter_per_sd'] for k in ['K','A','Am','W30']}).round(4).to_string())
print('\nInteraction t statistics (cell-clustered):')
print(pd.DataFrame({k: {n: reg[k]['inter'][n] / reg[k]['inter_se'][n] for n in names} for k in ['K','A','Am','W30']}).round(1).to_string())
print('\nBaseline slopes before adding any measure:')
print(pd.Series(reg['base']['beta']).round(4).to_string())
q=d.repayment_interval
counts=q.iloc[ridx].value_counts(dropna=False)
assert counts.sum()==546078 and len(counts)==4
print(counts)
alt=C0.copy()
alt[:,2]=q.isin(['monthly','bullet']).to_numpy(float)
sensitivity=run_models(Y[ridx],x,alt)
key=names[2]
rows_s=[]
for coding,model,controls in [('irregular',reg,C0),('monthly_or_bullet',sensitivity,alt)]:
    rows_s.append(dict(coding=coding,count=int(controls[ridx,2].sum()),baseline=model['base']['beta'][key],
        **{k+'_'+stat:model[k][stat][key] for k in ('K','A') for stat in ('ratio','inter_per_sd')}))
sens=pd.DataFrame(rows_s)
print(sens.round(5).to_string(index=False))
sens.to_csv(OUT/'repayment.csv',index=False)
RES['repayment_sensitivity']=rows_s
RES['repayment_counts']=counts.to_dict()
# Exact finite-support population with independent symmetric signs
from itertools import product
xx,ee,vv=np.array(list(product([-1.,1.],repeat=3))).T
yy=xx+ee
coef_demo=np.linalg.lstsq(np.column_stack([xx,yy-2*xx+vv]),yy,rcond=None)[0]
assert np.allclose(coef_demo,[1.5,.5])
print('Illustrative slope before and after adding M:',xx@yy/(xx@xx),coef_demo[0])
RES['slope_example']=[1.,float(coef_demo[0])]

okall = nb > 0
gall = allg
def wall(v, sel):
    v = np.asarray(v, dtype=float); gg = pd.factorize(gall[sel])[0]; n = np.bincount(gg)
    return v - (np.bincount(gg, weights=v) / n)[gg], gg, n
sel = np.flatnonzero(okall)
Xa = C0[sel] - C0[sel].mean(0)
Xaw = np.column_stack([wall(Xa[:, j], sel)[0] for j in range(5)])
yaw, gsel, nsel = wall(Y[sel], sel)
bet = np.linalg.lstsq(Xaw, yaw, rcond=None)[0]
cellmean = (np.bincount(gsel, weights=Y[sel]) / nsel)[gsel]
fitted = cellmean + Xaw @ bet; res0 = yaw - Xaw @ bet
print('Generating slopes:', {n: round(float(v), 4) for n, v in zip(names, bet)})
def null_durations():
    ds = permuted()                                           # default for loans outside the model
    r = res0[np.lexsort((rng.random(len(sel)), gsel))]        # residuals permuted within cell
    order = np.lexsort((np.arange(len(sel)), gsel))           # rows of each cell, in place
    rr = np.empty_like(r); rr[order] = r
    ystar = fitted + rr
    ds = ds.copy(); ds[sel] = np.clip(np.rint(np.expm1(ystar)), 0, 421).astype(int)
    return ds
rowsN = []
for r in range(20):
    ds = null_durations(); z = overlap(ds); out = run_models(outcome(ds)[ridx], z)
    rec = dict(draw=r + 1, r_K=corr(within(outcome(ds)), within(z['K'])), r_A=corr(within(outcome(ds)), within(z['A'])))
    for k in ['K','A']:
        rec[f'r2_{k}'] = out[k]['r2_main']
        for n in names:
            rec[f'ratio_{k}_{n}'] = out[k]['ratio'][n]
            rec[f'int_{k}_{n}'] = out[k]['inter_per_sd'][n]
            rec[f't_{k}_{n}'] = out[k]['inter'][n] / out[k]['inter_se'][n]
    rowsN.append(rec)
    print(f'draw {r+1:2d}/20  r(Y,K) {rec["r_K"]:.3f}  term x K per SD {rec["int_K_LnLoanTerm"]:+.4f} (t {rec["t_K_LnLoanTerm"]:+.1f})  term x A per SD {rec["int_A_LnLoanTerm"]:+.4f} (t {rec["t_A_LnLoanTerm"]:+.1f})')
CN = pd.DataFrame(rowsN); CN.to_csv(OUT/'calibrated_null.csv', index=False)
summ = CN.drop(columns='draw').agg(['mean','min','max']).T
print('\nCalibrated null, 20 draws:'); print(summ.round(4).to_string())
RES['calibrated_null'] = summ.to_dict('index')
summ.to_csv(OUT/'null_summary.csv')
print('Largest absolute mean interaction with A:',summ.loc[summ.index.str.startswith('int_A_'),'mean'].abs().max())
print('Largest absolute individual t with A:',CN.filter(regex='^t_A_').abs().max().max())
assert RES['reg_n']==546078 and len(CN)==20 and np.isfinite(CN.to_numpy()).all()
json.dump(RES, open(OUT/'results.json', 'w'), indent=1)
print('\nSaved', OUT/'results.json', OUT/'permutations.csv', OUT/'calibrated_null.csv')
