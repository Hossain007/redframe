"""Public indexing, assignment, grouping, and nullable regression cases."""
import pandas as pd
import redframe as rf
import numpy as np
from itertools import product
from collections import Counter

passed,failed=Counter(),Counter()
def compare(a,b):
    if isinstance(b,pd.DataFrame):
        assert isinstance(a,rf.DataFrame)
        assert list(a)==list(b)
        for k in b:compare(a[k],b[k])
    elif isinstance(b,pd.Series):
        assert list(a.index)==list(b.index)
        if str(b.dtype) in ('boolean','Int64','Float64','UInt64'):
            assert str(a.dtype)==str(b.dtype),(str(a.dtype),str(b.dtype))
        assert len(a)==len(b)
        for x,y in zip(a,b):
            if pd.isna(y):assert pd.isna(x),(x,y)
            else:assert x==y,(x,y)
    elif pd.isna(b):assert pd.isna(a)
    else:assert a==b,(a,b)

def check(label,fn,invalid=False):
    try:
        if invalid:
            for p in (pd,rf):
                try:fn(p)
                except (KeyError,ValueError,TypeError,IndexError,pd.errors.IndexingError):continue
                raise AssertionError(p.__name__+' accepted invalid input')
        else:
            exp=fn(pd)
            compare(fn(rf),exp)
        passed[label]+=1
    except Exception as e:
        if not failed[label]:print('FAIL',label,repr(e)[:150])
        failed[label]+=1

for truth in product([True,False,None],repeat=3):
    def boolean(p):return p.Series(list(truth),dtype='boolean')
    for op in ('__and__','__or__','__xor__'):
        for other in product([True,False,None],repeat=3):
            check(op,lambda p:getattr(boolean(p),op)(p.Series(list(other),dtype='boolean')))
    check('not',lambda p:~boolean(p))
    for op in ('any','all'):
        for skip in [True,False]:
            check(op,lambda p:getattr(boolean(p),op)(skipna=skip))
    check('mask',lambda p:p.Series([1.,2.,3.])[boolean(p)])
    check('mask frame',lambda p:p.DataFrame({'a':[1.,2.,3.]})[boolean(p)])

for seed in range(10):
    rng=np.random.default_rng(seed)
    nums=rng.integers(-10,10,9).tolist()
    nums[seed%9]=None
    def a(p):return p.Series(nums,dtype='Int64')
    for fn in (lambda s:s+5,lambda s:s*3,lambda s:s==0,lambda s:s<3,lambda s:s/3,lambda s:s.shift(-1),lambda s:s.iloc[::2],lambda s:s.fillna(4),lambda s:s.cumsum(),lambda s:s.cumsum(skipna=False),lambda s:s.cumprod(),lambda s:s.dropna()):
        check('nullable '+str(fn.__code__.co_names),lambda p:fn(a(p)))
    labels=rng.integers(0,4,10).tolist()
    def series(p):return p.Series(np.arange(len(labels),dtype=float),index=labels)
    check('duplicate labels list',lambda p:series(p).loc[labels[:3]])
    check('duplicate labels scalar',lambda p:series(p).loc[labels[0]])
    check('duplicate align',lambda p:series(p)+p.Series([2.,3.,5.],index=[0,0,1]))
    def df(p):return p.DataFrame(dict(a=np.arange(4),b=np.arange(4)*3),index=['a','b','c','d'])
    check('series mask alignment',lambda p:df(p).a.loc[p.Series([True,False,True,False],index=['b','a','d','c'])])
    check('label reverse',lambda p:df(p).loc['d':'a':-1])
    check('bad mask',lambda p:df(p).loc[p.Series([True],index=['a'])],True)
    check('bad loc',lambda p:df(p).loc[['z']],True)
    check('matrix plus series',lambda p:df(p)+p.Series({'b':3,'a':4}))
    check('frame align',lambda p:df(p)+df(p).iloc[1:,1:])
    for op in ('at','iat','loc','iloc'):
        def update(p):
            x=df(p)
            getattr(x,op)[(1,0) if op.startswith('i') else ('b','a')]=seed
            return x
        check('scalar assignment '+op,update)
    def multi(p):
        x=df(p)
        x.loc[['a','c'],['a','b']]=[[seed,2],[4,5]]
        x.iloc[1:3,0]=[1,5]
        x.loc[x.a>2,'b']=-1
        x.loc[:,'z']=x.a+x.b
        x.at['d','a']=np.nan
        return x
    check('multiple assignment',multi)
    def assignment(p):
        x=df(p)
        x.loc[['d','b'],'a']=p.Series([seed,6],index=['b','d'])
        return x
    check('aligned assignment',assignment)
    for k in (2**53,2**62,-2**62):
        v=[k+2,k,k+1,k+3,k+1]
        check('exact ranks',lambda p:p.Series(v).rank())
        check('exact nullable',lambda p:p.Series(v+[None],dtype='Int64'))
        check('exact nullable shift',lambda p:p.Series(v+[None],dtype='Int64').shift(1))
    check('bad merge indicator',lambda p:df(p).merge(df(p),on='a',indicator='a'),True)
    check('bad merge cross',lambda p:df(p).merge(df(p),on='a',how='cross'),True)
    check('bad merge combination',lambda p:df(p).merge(df(p),on='a',left_on='b'),True)
    check('bad merge suffix',lambda p:df(p).assign(b_x=0).merge(df(p),on='a'),True)
print(sum(passed.values()),'label and missing-value checks passed;',sum(failed.values()),'failed',dict(failed))
if failed:raise SystemExit(1)
