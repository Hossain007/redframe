"""Differential checks on signed ticks, exact half ties, missing values and overflow."""
import numpy as np
import redframe as rf
import pandas as pd
from itertools import product

rng = np.random.default_rng(42)
count = 0
for unit, width, method in product(("s","ms","us","ns"), (1,2,3,6,30,60,101,1000), ("round","floor","ceil")):
    ticks = np.r_[np.arange(-300,301), rng.integers(-10**9,10**9,500), np.iinfo("i8").min]
    arr = ticks.view(f"datetime64[{unit}]")
    freq = str(width) + unit
    actual = getattr(rf.Series(arr).dt,method)(freq)
    expected = getattr(pd.Series(arr).dt,method)(freq)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.values,expected.values)
    count += 1
for tick, method in [(2**63-1,"ceil"), (-2**63+1,"floor"), (2**63-1,"round"), (-2**63+1,"round")]:
    arr = np.array([tick],dtype="datetime64[ns]")
    for mod in (rf,pd):
        try:
            actual = getattr(mod.Series(arr).dt,method)("2ns")
        except (OverflowError, pd.errors.OutOfBoundsDatetime):
            assert tick > 0
        else:
            assert tick < 0 and np.isnat(actual.values[0])
    count += 1
for dtype,p in product(("int8","uint8","int16","uint16","int64","uint64","bool"),(-10,-2,-1,0,1,2,10)):
    values=np.array([0,2,1,0,3,3], dtype=dtype)
    if dtype in ("int64","uint64"):
        values += 2**54
    a,b=rf.Series(values).diff(p),pd.Series(values).diff(p)
    assert a.dtype==b.dtype, (dtype,p,a.dtype,b.dtype)
    pd.testing.assert_series_equal(pd.Series(a.values), b)
    count+=1
print(count, "datetime and discrete difference checks passed")
