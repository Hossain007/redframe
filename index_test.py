import redframe as rf
import pandas as pd
import numpy as np
from verify import same

count = 0


def check(f):
    global count
    x, y = f(rf), f(pd)
    if isinstance(y, (pd.Series, pd.DataFrame)):
        same(x, y)
    else:
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    count += 1


for seed in range(10):
    rng = np.random.default_rng(seed)
    x = rng.integers(-5, 5, 50)
    y = rng.integers(-8, 8, 31)
    for op in ("union", "intersection", "difference", "symmetric_difference"):
        check(lambda p: getattr(p.Index(x), op)(p.Index(y)))
    for op in (
        "unique",
        "drop_duplicates",
        "duplicated",
        "sort_values",
        "argmin",
        "argmax",
        "min",
        "max",
        "nunique",
        "isna",
        "notna",
    ):
        check(lambda p: getattr(p.Index(x), op)())
    for op in ("take", "delete"):
        check(lambda p: getattr(p.Index(x), op)([0, 2, 3]))
    check(lambda p: p.Index(x).get_indexer_for(y))
    check(lambda p: p.Index(x).get_indexer_non_unique(y)[1])
    check(lambda p: p.Index(x).isin(y))
    check(lambda p: p.Index(x).append(p.Index(y)))
    check(lambda p: p.Index(x).insert(1, 10))
    check(lambda p: p.Index(x).repeat(2))
    check(lambda p: p.Index(x).astype(float).to_series())
    check(lambda p: p.Index(x).to_frame())

    def multi(p):
        return p.MultiIndex.from_arrays(
            [x, x % 3, np.arange(len(x))], names=["x", "g", "i"]
        )

    for j in (0, 1, 2):
        check(lambda p: multi(p).get_level_values(j))
        check(lambda p: multi(p).levels[j])
        check(lambda p: multi(p).codes[j])
        check(lambda p: multi(p).droplevel(j))
    check(lambda p: multi(p).swaplevel())
    check(lambda p: multi(p).reorder_levels([2, 0, 1]))
    check(lambda p: multi(p).get_locs([slice(None), [0, 1]]))
    check(lambda p: multi(p).to_frame(index=False))
    for how in ("left", "inner", "outer", "right"):
        check(lambda p: p.Index(np.unique(x)).join(p.Index(np.unique(y)), how=how))
print(count, "index comparisons passed")
