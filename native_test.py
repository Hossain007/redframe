"""Regression cases for the CPU dispatcher, array ownership and null metadata."""
import numpy as np
import redframe as rf
from concurrent.futures import ThreadPoolExecutor
import os, gc, warnings
rng=np.random.default_rng(108)
assert rf._native is not None
checks=0
def same(a,b):
    global checks
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True)
    checks+=1
with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning)
    for n in (0,1,31,32,33,63,64,65,262143,262144,262145,1000003,2097153):
        data=rng.standard_normal(n)
        if n>1: data[-1]=np.nan
        for x in (data,data[::-1],np.full(n,np.nan),np.ones(n),np.where(np.arange(n)%33,data,np.nan)):
            a=rf.Series(x)
            same(a.mean(),np.nanmean(x))
            same(a.sum(),np.nansum(x))
            same(a.std(),np.nanstd(x,ddof=1))
            same(a.mean(skipna=False),np.mean(x))
            same(a.sum(min_count=n+1),np.nan)
    for x in ([np.inf,-np.inf],[np.inf,1.,np.nan],[-np.inf,np.nan],[0.,-0.,np.nan]):
        same(rf.Series(x).mean(),np.nanmean(x))
        same(rf.Series(x).sum(),np.nansum(x))
for n in (0,1,17,300001):
    x=np.arange(n,dtype=float)
    a=rf.DataFrame({'x':x}).x
    b=a.fillna(99.)
    c=b.fillna(33.)
    if n:
        x[0]=-9
        b.values[0]=42
        same(a.values[0],0)
        same(c.values[0],0)
        a.values[0]=np.nan
        same(a.fillna(-1.).values[0],-1.)
        same(b.values[0],42)
        borrowed=rf.DataFrame({'x':x},copy=False).x
        x[0]=np.nan
        same(borrowed.fillna(3).values[0],3)
        f=rf.DataFrame({'x':np.ones(n)})
        g=f.x.fillna(3)
        f.x.iloc[0]=7
        same(g.values[0],1)
        same(f.x.values[0],7)
        h=rf.DataFrame({'a':np.ones(n)})
        view=h.a.values
        view[-1]=np.nan
        same(h.a.fillna(42).values[-1],42)
    assert not np.shares_memory(a.values,b.values)
x=rng.normal(size=300019)
y=rng.normal(size=len(x))
x[::7]=np.nan
a,b=rf.Series(x),rf.Series(y)
held=(a+b).values[::7]
keep=held.copy()
def concurrent(i):
    if i%3==0: return (a+b).values
    if i%3==1: return a.fillna(i).values
    return a.mean()
with ThreadPoolExecutor(5) as pool:
    outputs=list(pool.map(concurrent,range(18)))
for i,out in enumerate(outputs):
    same(out,(x+y if i%3==0 else np.nan_to_num(x,nan=float(i)) if i%3==1 else np.nanmean(x)))
    if i%3!=2:
        out[:]=0
same(held,keep)
del outputs
gc.collect()
for i in range(10):
    x[:]=rng.standard_normal(len(x))
    same((a+b).values,x+y)
same(held,keep)
if hasattr(os,'fork'):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',DeprecationWarning)
        pid=os.fork()
    if pid==0:
        try:
            import signal
            signal.alarm(5)
            same((a+b).values,x+y)
            same(a.mean(),np.mean(x))
        except BaseException: os._exit(1)
        os._exit(0)
    assert os.waitpid(pid,0)[1]==0
print(checks,"native dispatch, ownership and concurrent checks passed, workers",rf._workers)
