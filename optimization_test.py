"""Regression cases for sample variance and exact-size mask compaction."""
import numpy as np
import pandas as pd
import redframe as rf

rng = np.random.default_rng(20261224)
checks = 0
for n in (0,1,2,7,64,10000,100001):
    x=rng.normal(size=n)
    for data in (x,x[::2],np.full(n,np.nan),np.full(n,1.25),np.where(x>0,x,np.nan)):
        a,b=rf.Series(data),pd.Series(data)
        for op in ("std","var"):
            for skip in (True,False):
                actual=getattr(a,op)(skipna=skip)
                expected=getattr(b,op)(skipna=skip)
                np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12,equal_nan=True)
                checks+=1
    if n>1:
        values=1e12 + np.arange(n,dtype=float)
        np.testing.assert_allclose(rf.Series(values).var(), n*(n+1)/12, rtol=1e-12)
        checks+=1
    for labels in (None,rf.RangeIndex(n*2,0,-2,name="backward"),rf.Index(np.arange(n)//2,name="repeated")):
        a=rf.DataFrame(dict(x=x,y=np.arange(n)), index=labels)
        for mask in (np.ones(n,bool),np.zeros(n,bool),x>0,np.arange(n)==0,np.arange(n)==n-1,(np.arange(2*n)%3==1)[::2]):
            pos=np.flatnonzero(mask)
            for key in (mask, rf.Series(mask,index=a.index)):
                result=a[key]
                np.testing.assert_array_equal(result.index.values,a.index.values[pos])
                np.testing.assert_array_equal(result.x.values,x[pos])
                np.testing.assert_array_equal(result.y.values,pos)
                assert result.index.name==a.index.name
                assert not np.shares_memory(result.x.values,x)
                checks+=1
        result=a[rf.Series([None if v<0 else True for v in x],index=a.index,dtype="boolean")]
        np.testing.assert_array_equal(result.x.values,x[x>=0])
        checks+=1
frame=rf.DataFrame({"x":[1,2,3]},index=["a","b","c"])
assert frame[rf.Series([True,False,True],index=["b","a","c"])].x.tolist()==[2,3]
checks+=1
print(checks,"variance and Boolean filtering checks passed")
for n in range(129):
    vals = rng.normal(size=n)
    vals[::5]=np.nan
    np.testing.assert_allclose(rf.Series(vals).sum(), np.nansum(vals),atol=1e-12,rtol=1e-12)
print(129,"sum checks passed")
