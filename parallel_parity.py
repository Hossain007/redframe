"""Differential checks for parallel kernels on independent and adversarial inputs."""
import numpy as np
import pandas as pd
import redframe as rf
from itertools import product
from concurrent.futures import ThreadPoolExecutor

rng=np.random.default_rng(319)
n=525321
x=rng.standard_normal(n)
x[::7]=np.nan
y=rng.standard_normal(n)
y[::5]=np.nan
data=dict(k=rng.integers(0,2000,n).astype(float),x=x,y=y)
a,b=rf.DataFrame(data),pd.DataFrame(data)
checks=0
def check(out,ref,atol=1e-10):
    global checks
    if isinstance(ref,pd.DataFrame):
        assert list(out)==list(ref)
    if hasattr(ref,'index'):
        np.testing.assert_array_equal(out.index.values,ref.index.values)
        out,ref=out.values,ref.values
    np.testing.assert_allclose(out,ref,atol=atol,rtol=1e-10,equal_nan=True)
    checks+=1
for mask in [x>0,x>20,x<20,y<0,np.arange(n)%2==1,np.ones(n,bool),np.arange(n)==n-1,np.arange(n)<140000]:
    check(a[mask],b[mask])
    check(a[rf.Series(mask)],b[pd.Series(mask)])
for width in (1,7,64,300,4500):
    for method in ('sum','mean','std','var'):
        check(getattr(a.x.rolling(width,1),method)(),getattr(b.x.rolling(width,1),method)())
for u,v in [(x,y),(x,x),(x,np.ones(n)),(np.full(n,np.nan),y),(x+50,y-10)]:
    for m in ['corr','cov']:
        check(getattr(rf.Series(u),m)(rf.Series(v)),getattr(pd.Series(u),m)(pd.Series(v)))
for method in ['dense','min','max','first','average']:
    for asc in (True,False):
        check(a.k.rank(method=method,ascending=asc),b.k.rank(method=method,ascending=asc))
for col in ['x','k']:
    for asc in (True,False):
        check(a.sort_values(col,ascending=asc),b.sort_values(col,kind='stable',ascending=asc))
for right in (np.arange(-5,1500,dtype=float),np.arange(100,300,dtype=float),np.array([2.,2.,3.]),np.array([.5,1.]),np.array([np.nan,1.])):
    payload=dict(k=right,z=rng.standard_normal(len(right)))
    check(a.merge(rf.DataFrame(payload),on='k',how='left'),b.merge(pd.DataFrame(payload),on='k',how='left'))
with ThreadPoolExecutor(2) as pool:
    for out in pool.map(lambda op:a.x.rolling(64,1).mean() if op else a[x>0],(True,False)):
        check(out,b.x.rolling(64,1).mean() if out.ndim==1 else b[x>0])
print(checks,"parallel parity checks passed at",rf._workers,"workers")
