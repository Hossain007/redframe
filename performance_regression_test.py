"""Parity checks for the 0.3.2 changes. Timings are kept separate."""
import numpy as np
import pandas as pd
import redframe as rf
from itertools import product

rng = np.random.default_rng(430)
checks = 0

def compare(left,right):
    global checks
    if isinstance(right,(pd.DataFrame,pd.Series)):
        np.testing.assert_array_equal(left.index.values,right.index.values)
        if isinstance(right,pd.DataFrame):
            np.testing.assert_array_equal(left.columns.values,right.columns.values)
        left,right=left.values,right.values
    np.testing.assert_allclose(left,right,atol=1e-10,rtol=1e-10,equal_nan=True)
    checks+=1

for n in (1023,1024,1025,4097,65537,250001):
    x=rng.normal(size=n)
    specials=np.array([-np.inf,-1.,-0.,0.,1.,np.inf,np.nan,-np.nan,np.nextafter(0.,1.)])
    x[::5]=np.resize(specials,len(x[::5]))
    for vals in (x, np.round(x,1),np.full(n,np.nan),np.zeros(n)):
        a,b=rf.Series(vals),pd.Series(vals)
        for asc in (True,False):
            expected=b.sort_values(ascending=asc,kind="stable")
            actual=a.sort_values(ascending=asc)
            compare(actual,expected)
            np.testing.assert_array_equal(actual.values.view("u8"),expected.values.view("u8"))
            checks+=1
            if n<=65537:
                for method in ("average","first","dense","min","max"):
                    compare(a.rank(method=method,ascending=asc),b.rank(method=method,ascending=asc))
for n in (0,1,7,8,9,63,64,65,123,128,10000):
    x=rng.normal(size=n)
    for k in (0,1,63,64,n-1,n):
        values=x.copy()
        if 0<=k<n:values[k]=np.nan
        a,b=rf.Series(values),pd.Series(values)
        for op in ("sum","mean"):
            compare(getattr(a,op)(),getattr(b,op)())
        compare(a.fillna(-5.),b.fillna(-5.))
        for op in ("add","sub","mul","truediv"):
            compare(getattr(a,op)(rf.Series(x+10)),getattr(b,op)(pd.Series(x+10)))
for n in (511,512,1025,4097):
    x=rng.normal(size=n)
    x[::7]=np.nan
    for extra in (-0.,1.,3.,np.nan,4095.,4096.,-1.,1.5,np.nextafter(7.,8.)):
        k=rng.integers(0,20,n).astype(float)
        k[::31]=extra
        data=dict(k=k,x=x,y=rng.normal(size=n))
        a,b=rf.DataFrame(data),pd.DataFrame(data)
        for cols in ("x",["x","y"]):
            compare(a.groupby("k")[cols].sum(),b.groupby("k")[cols].sum())
        for mask in (x>0,x<5,x>100):
            compare(a[mask],b[mask])
            compare(a.filter_rows('x','>',0),b[b.x>0])
        compare(a.sort_values('x'),b.sort_values('x',kind='stable'))
x=rng.normal(size=10000)
x[:13]=np.nan
x[100:9000]=np.nan
x[::7]=np.nan
for alpha,adjust,ignore,minimum in product((1.,.75,.01,1e-6),(True,False),(True,False),(0,10,700)):
    kw=dict(alpha=alpha,adjust=adjust,ignore_na=ignore,min_periods=minimum)
    compare(rf.Series(x).ewm(**kw).mean(),pd.Series(x).ewm(**kw).mean())
print(checks,"additional sorting, ranking, reduction, grouping, filtering and EWM checks passed")
before=checks
for width,ddof in product((1,2,7,64,1001),(0,1,3)):
    v=rng.normal(size=5000)
    v[::9]=np.nan
    v[1400:2000]=np.nan
    v[3000:3800]=5.
    for op in ("std","var"):
        left=getattr(rf.Series(v).rolling(width,1),op)(ddof=ddof)
        right=getattr(pd.Series(v).rolling(width,1),op)(ddof=ddof)
        # pandas can report a tiny nonzero std when a window becomes constant.
        if op=="std":
            np.testing.assert_allclose(left.values,right.values,atol=5e-7,rtol=1e-10,equal_nan=True)
            checks+=1
        else:
            compare(left,right)
print(checks-before,"additional trailing variance and standard deviation checks passed")
before=checks
for keys in ([],[0.],[0.,1.],[1.,0.],[0.,12.],[0.,4096.],[1.,1.],[-1.,2.],
             [0.,1.5],[1.,np.nan],[0.,999999.],[0.,1000000.]):
    raw=np.array(keys,dtype=float)
    right=dict(k=raw,b=np.arange(len(raw),dtype=float))
    for src in (np.empty(0),np.array([np.nan,-0.,-1.,1.,2.,3.,1.5,12.,4096.,999999.,1000000.])):
        left=dict(k=src,a=np.arange(len(src),dtype=float))
        result=rf.DataFrame(left).merge(rf.DataFrame(right),on="k",how="left")
        reference=pd.DataFrame(left).merge(pd.DataFrame(right),on="k",how="left")
        compare(result,reference)
print(checks-before,"additional left merge checks passed")
