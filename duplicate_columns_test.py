"""Positional behavior for repeated labels, including discontiguous repeats."""
import numpy as np
import pandas as pd
import redframe as rf

rng = np.random.default_rng(42)
count = 0

def check(a, b):
    global count
    assert a.shape == b.shape
    assert list(a.index) == list(b.index)
    if a.ndim == 2:
        assert list(a.columns) == list(b.columns)
    else:
        assert a.name == b.name
    np.testing.assert_array_equal(a.values, b.values)
    count += 1

for n in (1, 2, 15, 63):
    for labels in ("aab","aba","abb","aaa","aabca"):
        data = rng.standard_normal((n,len(labels)))
        a,b = [mod.DataFrame(data.copy(),columns=list(labels)) for mod in (rf,pd)]
        for op in (lambda f:f,lambda f:f.copy(),lambda f:f["a"],lambda f:f[["a","a"]],
                   lambda f:f.iloc[:,1],lambda f:f.iloc[:,[2,0]],lambda f:f.iloc[0],
                   lambda f:f.iloc[::-1], lambda f:f.loc[:,"a"],lambda f:f.round({"a":1}),
                   lambda f:f[np.arange(len(f))%2==0]):
            check(op(a),op(b))
        for f in (a,b):
            f.iloc[0,1] = -52.
        check(a,b)
        for f in (a,b):
            f.isetitem([0,2],np.full((n,2),8.))
        check(a,b)
        for f in (a,b):
            f.loc[:,"a"] = 0.
        check(a,b)
        check(rf.concat([a,a],axis=1),pd.concat([b,b],axis=1))
        del a["a"],b["a"]
        check(a,b)
print(count,"duplicate column checks passed")
