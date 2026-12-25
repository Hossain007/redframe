"""Run in a separate process with REDFRAME_THREADS=4."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import redframe as rf

assert rf._workers==4
rng=np.random.default_rng(954)
count=0
for n in (786431,786432,786433,2097151,2097152,2097153):
    a=rng.standard_normal(n)
    b=rng.random(n)+1
    a[::15]=np.nan
    x,y=rf.Series(a),rf.Series(b)
    for op in (np.add,np.subtract,np.multiply,np.divide):
        method={np.add:"add",np.subtract:"sub",np.multiply:"mul",np.divide:"truediv"}[op]
        for arg,other in ((y,b),(3.,3.)):
            np.testing.assert_array_equal(getattr(x,method)(arg).values,op(a,other))
            count+=1
    np.testing.assert_array_equal(x.fillna(-1.).values,np.where(np.isnan(a),-1.,a))
    count+=1
with ThreadPoolExecutor(max_workers=2) as pool:
    for values in pool.map(lambda _: (x+y).values,range(4)):
        np.testing.assert_array_equal(values,a+b)
        count+=1
print(count,"optional four-worker parity checks passed")
