"""Dense left joins must preserve order, values, names and copy isolation."""
import numpy as np
import pandas as pd
import redframe as rf

rng = np.random.default_rng(42)


def check(keys, right_keys, **kwargs):
    left = dict(k=keys, x=np.arange(len(keys)))
    values = rng.normal(size=len(right_keys))
    values[::13] = np.nan
    right = dict(k=right_keys, x=values)
    a, b = rf.DataFrame(left), rf.DataFrame(right)
    actual = a.merge(b, on="k", how="left", **kwargs)
    expected = pd.DataFrame(left).merge(pd.DataFrame(right), on="k", how="left", **kwargs)
    assert list(actual.columns) == list(expected.columns)
    np.testing.assert_array_equal(actual.index.values, expected.index.values)
    for k in expected.columns:
        np.testing.assert_array_equal(actual[k].values, expected[k].values)
        for src in (*left.values(), *right.values()):
            assert not np.shares_memory(actual[k].values, src)


for dtype in (np.int32, np.int64, np.uint64, np.float64):
    start = 10 if dtype is np.uint64 else -30
    keys = rng.integers(start, start + 70, 300001).astype(dtype)
    right_keys = rng.permutation(np.arange(start + 5, start + 65, 2)).astype(dtype)
    check(keys, right_keys)
    check(keys[:0], right_keys)
    check(keys[:100], np.repeat(right_keys, 2))
    check(keys[:100], right_keys, validate="m:1")
    check(keys[:100], right_keys, sort=True)

special = np.array([np.nan, np.inf, -np.inf, -1.5, -0.0, 0.0, 2.0, 3.0,
                    np.nextafter(2.0, 1.0), np.nextafter(0.0, 1.0), -3.0, 0.5])
for rhs in ([3, -3, 0, 2], [3, 2], [2, 0, -0.0], [-1.5, 0, 3], [np.nan, 2], []):
    check(special, np.asarray(rhs, float))

print("26 left join parity and memory independence checks passed")
