"""Differential checks against pandas 2.2.3. No network or external data."""
from collections import Counter
import warnings
import numpy as np
import pandas as pd
import redframe as rf

passed=Counter()
failures=Counter()

def same(a,b):
    if isinstance(b,pd.DataFrame):
        assert isinstance(a,rf.DataFrame)
        assert list(a.columns)==list(b.columns)
        np.testing.assert_array_equal(np.asarray(a.index),np.asarray(b.index))
        for k in b:same(a[k],b[k])
    elif isinstance(b,pd.Series):
        assert isinstance(a,rf.Series)
        np.testing.assert_array_equal(np.asarray(a.index),np.asarray(b.index))
        same(a.values,b.to_numpy())
    elif isinstance(b,np.ndarray):
        if b.dtype.kind in "iuMm":
            np.testing.assert_array_equal(a,b)
        elif b.dtype.kind=="f":
            np.testing.assert_allclose(np.asarray(a,dtype=float),b,rtol=1e-10,atol=1e-10)
        else:
            assert len(a)==len(b)
            for x,y in zip(a,b):
                if pd.isna(y):assert pd.isna(x)
                else:assert x==y
    else:
        np.testing.assert_equal(a,b)

def check(label,fn,invalid=False):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FutureWarning)
        try:
            if invalid:
                for p in (pd,rf):
                    try:fn(p)
                    except (ValueError,TypeError,KeyError,IndexError,pd.errors.IndexingError):continue
                    raise AssertionError(f"{p.__name__} accepted invalid input")
            else:
                expected=fn(pd)
                same(fn(rf),expected)
            passed[label]+=1
        except Exception as exc:
            if not failures[label]:print('FAIL',label,repr(exc)[:280])
            failures[label]+=1

for seed in range(6):
    rng=np.random.default_rng(seed)
    n=[0,1,2,6,17,37][seed]
    vals=rng.normal(size=n)
    vals[::4]=np.nan
    vals[1::7]=np.inf
    vals[3::9]=-np.inf
    stamps=np.datetime64('2026-01-01','ns')+rng.integers(0,4,n).cumsum()
    for w in (0,1,3,8):
        for closed in ('left','right','both','neither'):
            for center in (False,True):
                for op in ('min','max','count','mean','sum','std','var','median'):
                    def result(p):
                        s=p.Series(vals)
                        return getattr(s.rolling(w,min_periods=0,center=center,step=2,closed=closed),op)()
                    check('fixed '+op,result)
    for closed in ('left','right','both','neither'):
        for op in ('mean','sum','count','max','min','std','var'):
            for center in (False,True):
                def result(p):
                    s=p.Series(vals,index=stamps)
                    return getattr(s.rolling('4ns',min_periods=1,center=center,closed=closed),op)()
                check('time '+op,result)
    for op in ('mean','sum','min','max','count','var','std','median'):
        check('expanding '+op,lambda p:getattr(p.Series(vals).expanding(2),op)())
    for bad in (-1,1.5,True):
        check('invalid window',lambda p:p.Series(vals).rolling(bad).sum(),True)

for base in (2**53,2**62,-2**62,0):
    for direction in ('nearest','forward','backward'):
        for exact in (False,True):
            for tol in (None,0,1,3):
                for dt in ('int64','datetime64[ns]','timedelta64[ns]'):
                    def result(p):
                        left=p.DataFrame({'t':np.array([base+i for i in [0,1,2,3,4,8]],dtype=dt)})
                        right=p.DataFrame({'t':np.array([base+i for i in [0,2,2,5,7]],dtype=dt),'v':np.arange(5)})
                        tolerance=tol
                        if tol is not None and dt!='int64':
                            from datetime import timedelta
                            tolerance=pd.Timedelta(tol,unit='ns') if p is pd else np.timedelta64(tol,'ns')
                        return p.merge_asof(left,right,on='t',direction=direction,tolerance=tolerance,allow_exact_matches=exact)
                    check('asof '+dt,result)

def finish():
    print(sum(passed.values()),'edge checks passed;',sum(failures.values()),'failed',dict(failures))
    if failures: raise SystemExit(1)

if __name__=='__main__':finish()
