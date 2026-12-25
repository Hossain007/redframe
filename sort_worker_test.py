"""Run with REDFRAME_THREADS=4 to exercise the parallel stable sort."""
import numpy as np
import pandas as pd
import redframe as rf

rng = np.random.default_rng(945)
assert rf._workers > 1
n = 300001
x = rng.standard_normal(n)
x[::7] = np.resize([-np.inf, np.inf, np.nan, -np.nan, 0., -0., 1.], len(x[::7]))
for values in (x, x.round(1), np.full(n, np.nan), np.ones(n), x*1e-10+1.,
               rng.integers(0, 2**64, n, dtype=np.uint64).view(float)):
    a = rf.Series(values)
    b = pd.Series(values)
    for asc in (True, False):
        ordered = a.sort_values(ascending=asc)
        expected = b.sort_values(ascending=asc, kind="stable")
        np.testing.assert_array_equal(ordered.index.values, expected.index.values)
        np.testing.assert_array_equal(ordered.values.view("u8"), expected.values.view("u8"))
        for method in ("average", "first", "min", "max", "dense"):
            np.testing.assert_array_equal(a.rank(method=method, ascending=asc).values,
                                          b.rank(method=method, ascending=asc).values)
print("Parallel stable sort and rank checks passed")
