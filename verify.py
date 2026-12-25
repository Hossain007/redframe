import pandas as pd
import numpy as np
import redframe as rf


def same(a, b):
    if isinstance(b, pd.DataFrame):
        assert list(a.columns) == list(b.columns)
        np.testing.assert_array_equal(a.index, b.index)
        for k in a.columns:
            same(a[k], b[k])
    elif isinstance(b, pd.Series):
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_allclose(a.values, b.values, atol=1e-10, rtol=1e-10)
    else:
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def dataset(n, seed=12, missing=0.1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    x[rng.random(n) < missing] = np.nan
    k = rng.integers(0, 1000, n).astype(float)
    return dict(k=k, x=x, y=rng.normal(size=n))


if __name__ == "__main__":
    total = 0
    for i, n in enumerate([0, 1, 2, 3, 7, 16, 31, 50, 101, 255, 1001, 5000]):
        data = dataset(n, i, 1 if n == 3 else 0.25)
        data["k"][::7] = np.nan
        data["x"][::5] = 2 if n != 3 else np.nan
        rhs = dict(k=np.arange(501, dtype=float), z=np.arange(501, dtype=float) * 2)
        a, b = rf.DataFrame(data), pd.DataFrame(data)
        x, y = a["x"], b["x"]

        def check(u, v):
            global total
            same(u, v)
            total += 1

        for op in "sum count mean min max var std".split():
            for u, v in [(x, y), (a, b)]:
                check(getattr(u, op)(), getattr(v, op)())
            if op not in ("var", "std"):
                check(getattr(a.groupby("k"), op)(), getattr(b.groupby("k"), op)())
        for op in "cumsum cumprod diff shift dropna".split():
            check(getattr(x, op)(), getattr(y, op)())
        for f in [
            lambda s: s + 3,
            lambda s: s - 4,
            lambda s: s * 2,
            lambda s: s / 3,
            lambda s: s.fillna(4),
        ]:
            check(f(x), f(y))
        for w, m in [(1, None), (3, 0), (7, 3), (10, None)]:
            for op in ("sum", "mean"):
                check(getattr(x.rolling(w, m), op)(), getattr(y.rolling(w, m), op)())
        for asc in (True, False):
            check(
                a.sort_values("x", asc),
                b.sort_values("x", ascending=asc, kind="stable"),
            )
        check(a.filter_rows("x", ">", 0), b[y > 0])
        check(
            a.merge(rf.DataFrame(rhs), on="k", how="left"),
            b.merge(pd.DataFrame(rhs), on="k", how="left"),
        )
    print(total, "differential checks passed")
