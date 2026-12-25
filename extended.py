import io, tempfile, traceback
import numpy as np
import pandas as pd
import redframe as rf
from pathlib import Path
from collections import Counter


def equal(x, y):
    if isinstance(y, pd.DataFrame):
        assert isinstance(x, rf.DataFrame)
        assert list(x.columns) == list(y.columns), (list(x.columns), list(y.columns))
        equal(x.index, y.index)
        for k in y:
            equal(x[k], y[k])
    elif isinstance(y, pd.Series):
        assert isinstance(x, rf.Series)
        equal(x.index, y.index)
        equal(x.values, y.values)
    elif isinstance(y, (np.ndarray, pd.Index)):
        a, b = np.asarray(x), np.asarray(y)
        assert a.shape == b.shape, (a.shape, b.shape)
        if b.dtype.kind in "fiub":
            np.testing.assert_allclose(
                a.astype(float), b, rtol=1e-9, atol=1e-9, equal_nan=True
            )
        elif b.dtype.kind == "M":
            np.testing.assert_array_equal(a, b)
        else:
            for v, w in zip(a, b):
                if isinstance(w, tuple):
                    assert tuple(v) == w
                else:
                    assert v == w or pd.isna(v) and pd.isna(w), (v, w)
    else:
        assert x == y or pd.isna(x) and pd.isna(y), (x, y)


passed = Counter()
failed = Counter()


def check(name, func):
    try:
        expected = func(pd)
        actual = func(rf)
        equal(actual, expected)
        passed[name] += 1
    except Exception as e:
        if not failed[name]:
            print("FAIL", name, repr(e)[:250])
            traceback.print_exc(limit=3)
        failed[name] += 1


for seed in range(12):
    rng = np.random.default_rng(seed)
    n = seed * 4 + 1
    data = dict(
        city=rng.choice(["Paris", "Rabat", "Rome"], n).astype(object),
        k=rng.integers(-2, 4, n),
        v=rng.normal(size=n),
    )
    data["v"][::4] = np.nan
    rhs = dict(
        city=rng.choice(["Paris", "Rabat", "Nice"], n).astype(object),
        k=rng.integers(-2, 3, n),
        v=rng.normal(size=n),
    )

    def frame(p):
        return p.DataFrame(data)

    for how in ["inner", "left", "right", "outer"]:
        for keys in ["city", "k", ["city", "k"]]:
            check(
                "merge " + how + str(keys),
                lambda p: frame(p).merge(p.DataFrame(rhs), on=keys, how=how),
            )
    for k in ["city", "k", ["city", "k"]]:
        for op in "sum mean size count min max median nunique".split():
            check("group " + op, lambda p: getattr(frame(p).groupby(k)["v"], op)())
        check("transform", lambda p: frame(p).groupby(k)["v"].transform("mean"))
        for keep in ("first", "last", False):
            check("drop duplicates", lambda p: frame(p).drop_duplicates(k, keep=keep))
    for op in "sum mean count min max std var".split():
        for m in (1, 3):
            check(
                "rolling " + op,
                lambda p: getattr(frame(p)["v"].rolling(4, min_periods=m), op)(),
            )
    for op in "ffill bfill interpolate cumsum cumprod isna notna abs".split():
        check(op, lambda p: getattr(frame(p)["v"], op)())
    for period in [-2, 0, 1, 3]:
        check("shift", lambda p: frame(p)["v"].shift(period))
        check("diff", lambda p: frame(p)["v"].diff(period))
    for f in [
        lambda d: d.set_index(["city", "k"]).reset_index(),
        lambda d: d.loc[0:3, ["k", "v"]],
        lambda d: d.iloc[::-1, 1:],
        lambda d: d[d["k"] > 0],
        lambda d: d.dropna(),
        lambda d: d.assign(z=lambda x: x["v"] * 4),
        lambda d: d.sort_values(["city", "k"], kind="stable"),
        lambda d: d.melt(id_vars="city"),
        lambda d: d["city"].str.upper(),
        lambda d: d["city"].str.contains("a"),
        lambda d: d.groupby("city", as_index=False).sum(),
        lambda d: d["k"].value_counts(),
        lambda d: d["v"].describe(),
    ]:
        check(
            "frame " + str(f.__code__.co_firstlineno) + " " + str(f.__code__.co_names),
            lambda p: f(frame(p)),
        )
    check("concat", lambda p: p.concat([frame(p), frame(p)], ignore_index=True))
    check(
        "pivot_table",
        lambda p: frame(p).pivot_table(
            index="city", columns="k", values="v", aggfunc="sum"
        ),
    )
    check(
        "aligned",
        lambda p: p.Series([2.0, 3.0], index=["b", "a"])
        + p.Series([4.0, 5.0], index=["b", "c"]),
    )
    check(
        "json",
        lambda p: p.read_json(
            io.StringIO(frame(p).to_json(orient="records")), orient="records"
        ),
    )

    def parquet(p):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.parquet"
            frame(p).set_index("city").to_parquet(path)
            return p.read_parquet(path)

    check("parquet", parquet)
for text in [
    "a,b\n1,2\n3,4\n",
    'name,v\r\n"one, two",1\r\n"line\nbreak",2\r\n',
    'x,y\n"a""b",\n,1\n',
    "a,b\nhello,4",
    "a,b\n",
    "a,b\nα,1.3\nß,2.4\n",
]:
    check("csv", lambda p: p.read_csv(io.StringIO(text)))
for field in [
    "year",
    "month",
    "day",
    "quarter",
    "dayofweek",
    "dayofyear",
    "hour",
    "minute",
]:
    check(
        "dates",
        lambda p: getattr(
            p.to_datetime(p.Series(["2024-02-29", "2026-01-03", None])).dt, field
        ),
    )
check("range", lambda p: p.date_range("2026-01-01", periods=5))
check(
    "null merge",
    lambda p: p.DataFrame({"a": [1.0, np.nan, 2.0]}).merge(
        p.DataFrame({"a": [np.nan, 1.0, np.nan]}), on="a", how="outer"
    ),
)
print(sum(passed.values()), "passed", sum(failed.values()), "failed", failed)
if failed:
    raise SystemExit(1)
