"""H. Hamam. Run after reproduce.py in the same directory."""
import numpy as np, pandas as pd, os, hashlib, json
from pathlib import Path
out=Path('extension'); out.mkdir(exist_ok=True)
p=Path(os.environ.get('KIVA_PATH','kiva_loans.csv'))
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b20efc20de600b27608d69fe07e728b00a075c3db29849e146b717098f778d92'
d=pd.read_csv(p,usecols=['sector','posted_time','funded_time','country','id'])
for k in ['posted_time','funded_time']:
    d[k]=pd.to_datetime(d[k],utc=True,format='mixed',errors='coerce')
d=d.loc[(d.funded_time>=d.posted_time)&d.sector.notna()].sort_values(['sector','posted_time','id']).reset_index(drop=True)
s=d.posted_time.values.astype('datetime64[s]').astype('int64')
e=d.funded_time.values.astype('datetime64[s]').astype('int64')
m=d.posted_time.dt.strftime('%Y-%m')
idx=np.flatnonzero(m.between('2014-04','2017-04'))
assert len(idx)==549130
y=np.log1p((e-s)/86400)
H=[1,3,7,14,30,60]
keys=['stock','full']+[k+str(h) for h in H for k in ['fixed','stop']]
v={k:np.zeros(len(d),dtype=int) for k in keys}
for ix in d.groupby('sector').indices.values():
    a=s[ix]; b=e[ix]; start=a.searchsorted(a,'right')
    stock=a.searchsorted(a,'left')-np.sort(b).searchsorted(a,'left')
    v['stock'][ix]=stock
    v['full'][ix]=stock+a.searchsorted(b,'right')-start
    for h in H:
        end=a+h*86400
        v['fixed'+str(h)][ix]=stock+a.searchsorted(end,'right')-start
        v['stop'+str(h)][ix]=stock+a.searchsorted(np.minimum(b,end),'right')-start
    for j in ix[::5000]:
        assert v['full'][j]==((a<s[j])&(b>=s[j])).sum()+((a>s[j])&(a<=e[j])).sum()
def profile(i):
    g=pd.factorize(pd.MultiIndex.from_arrays([d.sector.iloc[i],m.iloc[i]]))[0]
    n=np.bincount(g)
    def w(z): return z[i]-(np.bincount(g,z[i])/n)[g]
    yy=w(y)
    return dict(n=len(i),**{k:np.corrcoef(yy,w(z))[0,1] for k,z in v.items()})
rows={'all':profile(idx)}
for key,series in [('sector',d.sector),('country',d.country),('year',m.str[:4])]:
    for group in series.iloc[idx].value_counts().index[:5 if key=='country' else 15]:
        rows[key+' '+str(group)]=profile(idx[series.iloc[idx].values==group])
t=pd.DataFrame(rows).T;t.to_csv(out/'profiles.csv');print(t[['n','stock','full','fixed14','stop14']]);print(t.iloc[0])
# Independent focal draws from the analytical construction. A positive control
# imposes a different launch-stock slope in mark F.
rng=np.random.default_rng(20261223)
records=[]
for rate in [0.5,1.,2.]:
    for effect in [0.,.02]:
        for draw in range(1000):
            slopes=[]
            for j,(n,prob) in enumerate([(2000,.5),(1000,.1),(1000,.9)]):
                A=rng.poisson(6*rate,n)
                B=rng.random(n)<np.clip(prob+effect*(j==1)*(A-6*rate),0,1)
                K=A+rng.poisson(rate*(1+8*B))
                Y=B*np.log(5)
                def slope(x):
                    z=x-x.mean()
                    return z@Y/(z@z)
                slopes.append([slope(A),slope(K)])
            f,z=np.array(slopes[1:])-slopes[0]
            records.append([rate,effect,draw,*f,*z])
r=pd.DataFrame(records,columns=['rate','effect','draw','FA','FK','ZA','ZK'])
r.to_csv(out/'draws.csv',index=False)
r['bothK']=(r.FK<0)&(r.ZK<0);r['bothA']=(r.FA<0)&(r.ZA<0)
q=r.groupby(['rate','effect']).mean().drop(columns='draw')
print(q);q.to_csv(out/'means.csv')
print(r.groupby(['rate','effect']).FA.quantile([.025,.975]))
