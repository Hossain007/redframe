import numpy as np
import pandas as pd
import redframe as rf
from verify import same

nchecks = 0


def check(f):
    global nchecks
    a, b = f(rf), f(pd)
    same(a, b)
    nchecks += 1


for seed in range(10):
    rng = np.random.default_rng(seed)
    n = seed * 13 + 3
    x = rng.integers(-10, 10, n).astype(float)
    y = rng.normal(size=n)
    x[::5] = np.nan
    y[::7] = np.nan
    for method in ("min", "max", "average", "dense", "first"):
        for ascending in (False, True):
            for pct in (False, True):
                check(
                    lambda p: p.Series(x).rank(
                        method=method, ascending=ascending, pct=pct
                    )
                )
    for adjust in (True, False):
        for ignore in (True, False):
            check(
                lambda p: p.Series(x)
                .ewm(alpha=0.3, adjust=adjust, ignore_na=ignore, min_periods=2)
                .mean()
            )
    for op in ("cummin", "cummax"):
        check(lambda p: getattr(p.Series(x), op)())
    for method in ["pearson", "spearman"]:
        check(lambda p: p.Series(x).corr(p.Series(y), method=method))
    check(lambda p: p.Series(x).cov(p.Series(y)))
    a = dict(t=np.sort(rng.integers(-50, 50, n)), x=x)
    b = dict(t=np.sort(rng.integers(-50, 50, n)), y=y)
    for direction in ("nearest", "backward", "forward"):
        for exact in (True, False):
            check(
                lambda p: p.merge_asof(
                    p.DataFrame(a),
                    p.DataFrame(b),
                    on="t",
                    direction=direction,
                    tolerance=3,
                    allow_exact_matches=exact,
                )
            )
print(nchecks, "analytics comparisons passed")
for n in (1023, 1024, 1025, 65536):
    x = np.resize(
        np.array(
            [np.nan, 2.0, -0.0, 0.0, 1.0, np.inf, -np.inf, -1.0, np.nan, 1e-300, -1e300]
        ),
        n,
    )
    for asc in (True, False):
        same(
            rf.Series(x).sort_values(ascending=asc),
            pd.Series(x).sort_values(ascending=asc, kind="stable"),
        )
print("8 sorting boundary checks passed")
for seed in range(10):
    x = np.random.default_rng(seed).normal(size=100)
    x[::9] = np.nan
    for op in ("skew", "kurt"):
        check(lambda p: getattr(p.Series(x), op)())
    for right in (True, False):
        check(lambda p: p.cut(p.Series(x), 5, labels=False, right=right))
    check(lambda p: p.qcut(p.Series(x), 4, labels=False))
print("50 additional moment and binning checks passed")
