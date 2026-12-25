import redframe as rf
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile, sqlite3, io
from verify import same
from importlib.util import find_spec

def available(name):
    if find_spec(name) is not None:
        return True
    print("SKIPPED optional integration requiring", name)
    return False

dataset = dict(city=["Paris", "Rabat", "Rome"], n=[1, 2, 3], score=[2.0, 4.0, 8.0])


def assert_data(a, b):
    assert list(a) == list(b)
    np.testing.assert_array_equal(a.index, b.index)
    for k in a:
        np.testing.assert_array_equal(a[k].values, b[k].values)


with tempfile.TemporaryDirectory() as d:
    a = rf.DataFrame(dataset)
    b = pd.DataFrame(dataset)
    for fmt in ["feather", "orc", "parquet", "excel", "csv", "json"]:
        path = Path(d) / ("data." + ("xlsx" if fmt == "excel" else fmt))
        kw = dict(index=False) if fmt in ("csv", "excel", "parquet") else {}
        getattr(a, "to_" + fmt)(path, **kw)
        assert_data(getattr(rf, "read_" + fmt)(path), b)
        assert_data(getattr(pd, "read_" + fmt)(path), b)
        getattr(b, "to_" + fmt)(path, **kw)
        assert_data(getattr(rf, "read_" + fmt)(path), b)
    with sqlite3.connect(":memory:") as con:
        a.to_sql("cities", con, index=False)
        assert_data(rf.read_sql("cities", con), b)
        assert_data(
            rf.read_sql_query("select * from cities where n > ?", con, params=(1,)),
            b.iloc[1:].reset_index(drop=True),
        )
    assert_data(rf.get_dummies(a), pd.get_dummies(b))
    assert_data(rf.crosstab(a.city, a.n), pd.crosstab(b.city, b.n))
    assert_data(a.select_dtypes(include="number"), b.select_dtypes(include="number"))
    assert_data(
        a.set_index("city").join(a.set_index("city"), rsuffix="_2"),
        b.set_index("city").join(b.set_index("city"), rsuffix="_2"),
    )
    assert_data(
        a[["n", "score"]].stack().unstack(), b[["n", "score"]].stack().unstack()
    )
    assert_data(
        a.rename(columns={"score": "number"}), b.rename(columns={"score": "number"})
    )
    assert "Paris" in a.to_string()
    assert "Rabat" in a.to_markdown()
    assert "&lt;" in rf.DataFrame({"a": ["<"]}).to_html()
    for freq in ("D", "3h", "30min"):

        def example(p):
            x = p.Series(
                np.arange(20, dtype=float),
                index=p.date_range("2026-01-01", periods=20, freq="h"),
            )
            return x.resample(freq).mean()

        same(example(rf), example(pd))
    print("I/O and integration checks passed")
assert_data(a.query("n >= 2 and score < 8"), b.query("n >= 2 and score < 8"))
assert_data(a.eval("gross = n * score"), b.eval("gross = n * score"))
assert_data(rf.read_xml(io.StringIO(a.to_xml(index=False))), b)
assert_data(
    rf.from_dummies(rf.get_dummies(a.city)), pd.from_dummies(pd.get_dummies(b.city))
)
for fmt in ("pickle",):
    out = io.BytesIO()
    a.to_pickle(out)
    out.seek(0)
    assert_data(rf.read_pickle(out), b)
for op in ("plot", "hist", "boxplot"):
    import matplotlib.pyplot as plt

    getattr(a, op)()
    plt.close("all")
for tz in ("Europe/Paris", "America/New_York"):
    x = rf.Series([1.0, 2.0], index=rf.date_range("2026-01-01", periods=2))
    loc = x.tz_localize("UTC").tz_convert(tz)
    assert loc.index[0].hour == (1 if tz == "Europe/Paris" else 19)
print("Expression, XML, plotting, pickle and timezone checks passed")
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "data.dta"
    a.to_stata(path, write_index=False)
    assert_data(pd.read_stata(path), b)
    assert_data(rf.read_stata(path), b)
    mixed = pd.DataFrame(dict(text=["café","", "à"], i=np.array([-12,2,7],dtype="int8"),
        j=np.array([1000,3,-4],dtype="int16"), k=np.array([70000,3,-4],dtype="int32"),
        f=np.array([2.5,np.nan,4],dtype="float32"), d=[np.nan,1.,2.]))
    for order in ["<", ">"]:
        mixed.to_stata(path, version=114, write_index=False, byteorder=order)
        assert_data(rf.read_stata(path), mixed)
        assert_data(rf.read_stata(path, columns=["k","text"]), mixed[["k","text"]])
        try:
            rf.read_stata(io.BytesIO(path.read_bytes()[:-1]))
        except ValueError:
            pass
        else:
            raise AssertionError("Truncated Stata file accepted")
    print("Stata 114 cross-read and malformed input checks passed")
    if available("h5py"):
        path = Path(d) / "numeric.h5"
        a[["n", "score"]].to_hdf(path, key="df")
        assert_data(rf.read_hdf(path), b[["n", "score"]])
    path = Path(d) / "multi.xlsx"
    with rf.ExcelWriter(path) as book:
        a.to_excel(book, sheet_name="one", index=False)
        a.to_excel(book, sheet_name="two", index=False)
    with rf.ExcelFile(path) as book:
        assert book.sheet_names == ["one", "two"]
        assert_data(book.parse("two"), b)
assert_data(rf.read_html(io.StringIO(a.to_html(index=False)))[0], b)
print("Multi-sheet Excel and HTML checks passed")
for dtype in ("Int64", "Float64", "Int32", "UInt8"):
    col = rf.Series([1, None, 3], dtype=dtype)
    assert col.isna().tolist() == [False, True, False]
    assert col.sum() == 4 and col.mean() == 2 and col.count() == 2
    assert str(col.dtype) == dtype
assert rf.Series(["a", None, "b"], dtype="string").str.upper().tolist() == [
    "A",
    None,
    "B",
]
assert rf.Series([[1, 2], [], [3]]).list.flatten().tolist() == [1, 2, 3]
assert rf.Series([{"x": 1}, {"x": 2}]).struct.field("x").sum() == 3
assert rf.Series([0.0, 1.0]).sparse.density == 0.5
assert a[["n", "score"]].sparse.to_coo().shape == (3, 2)
assert "background-color" in a.style.highlight_max().to_html()
if available("xarray"):
    assert a.to_xarray().n.values.tolist() == [1, 2, 3]
s = rf.Series([1.0, 2.0], index=rf.date_range("2026-01-01", periods=2))
assert list(s.to_period("D").to_timestamp().index.values) == list(s.index.values)
assert rf.infer_freq(rf.date_range("2026-01-01", periods=10)) == "D"
print("Nullable, list, struct, sparse, style and period checks passed")
