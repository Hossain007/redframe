"""Compaction on narrow and wide numeric frames and at chunk boundaries."""
import numpy as np
import redframe as rf
rng=np.random.default_rng(864)
count=0
for n in [65535,65536,262151]:
    for width in [1,2,3,4,5,6]:
        data={str(j):rng.normal(size=n) for j in range(width)}
        data['0'][::31]=np.nan
        f=rf.DataFrame(data)
        for mask in [np.zeros(n,bool),np.ones(n,bool),rng.random(n)<.45,np.arange(n)==n-1,np.arange(n)<127]:
            g=f[mask]
            np.testing.assert_array_equal(g.index.values,np.flatnonzero(mask))
            for k,v in data.items():
                np.testing.assert_array_equal(g[k].values,v[mask])
                assert not np.shares_memory(g[k].values,f[k].values)
            count+=1
print(count,'mask compaction checks passed at',rf._workers,'workers')
