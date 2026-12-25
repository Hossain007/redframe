from verify import same
import redframe as rf
import pandas as pd
import numpy as np
from collections import Counter

count=0
fail=Counter()
def check(name,fn):
    global count
    try:
        same(fn(rf),fn(pd))
        count+=1
    except Exception as exc:
        if not fail[name]: print(name,repr(exc)[:230])
        fail[name]+=1

for seed in range(6):
    rng=np.random.default_rng(seed)
    n=(0,1,7,22,55,99)[seed]
    k=rng.choice([0.,7.,100.,np.nan],n)
    z=rng.integers(-2,3,n)
    x=rng.normal(size=n)
    x[::5]=np.nan
    x[k==100]=np.nan
    data={'k':k,'x':x,'z':z}
    for sort in (True,False):
        for dropna in (True,False):
            def group(p):
                return p.DataFrame(data).groupby("k",dropna=dropna,sort=sort)
            for op in ('std','var'):
                for ddof in (0,1,2):
                    check(op,lambda p:getattr(group(p)['x'],op)(ddof=ddof))
            for op in ('cummin','cummax','cumprod','cumsum'):
                for skip in (True,False):
                    check(op,lambda p:getattr(group(p)['x'],op)(skipna=skip))
                    check(op+' integer',lambda p:getattr(group(p)['z'],op)(skipna=skip))
            for op in ('ngroup','cumcount'):
                for asc in (True,False):
                    check(op,lambda p:getattr(group(p),op)(ascending=asc))
            for op in ('head','tail'):
                for rows in (-2,0,1,4):
                    check(op,lambda p:getattr(group(p),op)(rows))
            for least in (0,1,4):
                check('sum',lambda p:group(p)['x'].sum(min_count=least))
            check('named agg',lambda p:group(p).agg(total=('x','sum'),n=('x','count'),avg=('x','mean')))
print(count,'group checks passed;',sum(fail.values()),'failed',dict(fail))
if fail:raise SystemExit(1)
