import redframe as rf
import pandas as pd
import numpy as np
from verify import same


def data(p):
    return p.DataFrame(
        dict(x=[np.nan, 2.0, np.nan, 1.0, 2.0, 4.0, np.nan, 9.0], y=np.arange(8))
    )


count = 0


def check(f):
    global count
    same(f(rf), f(pd))
    count += 1


for w in (1, 2, 3, 4, 7, 10):
    for op in ("sum", "count", "min", "max", "mean", "var", "std"):
        for m in (1, w):
            check(
                lambda p: getattr(
                    data(p)["x"].rolling(w, min_periods=m, step=2, center=True), op
                )()
            )
for ascending in (True, False):
    for na in ("first", "last"):
        check(
            lambda p: data(p).sort_values(
                "x", ascending=ascending, na_position=na, kind="stable"
            )
        )
for limit in (1, 2, 3):
    check(lambda p: data(p).fillna(0, limit=limit))


def update(p):
    d = data(p)
    d.fillna(1, inplace=True)
    d.drop_duplicates("x", inplace=True)
    d.rename(columns={"x": "value"}, inplace=True)
    d.set_index("y", inplace=True, verify_integrity=True)
    d.sort_values("value", inplace=True)
    return d


check(update)
check(
    lambda p: data(p).merge(
        p.DataFrame({"z": [1, 2, 3]}), left_on="y", right_index=True, how="left"
    )
)
check(
    lambda p: data(p)
    .set_index("y")
    .merge(p.DataFrame({"z": [1, 2, 3]}), left_index=True, right_index=True, how="left")
)
print(count, "additional parameter checks passed")
