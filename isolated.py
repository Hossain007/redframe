"""Fresh process smoke test. Reject any pandas import in this process."""

import sys

sys.modules["pandas"] = None
import redframe as rf
from io import StringIO

df = rf.read_csv(StringIO("city,n\nParis,1.5\nRome,3.0\nParis,2.0\n"))
assert df.groupby("city")["n"].sum().tolist() == [3.5, 3.0]
assert df.merge(df, on="city").shape == (5, 3)
assert df.n.rolling(2).mean().values[-1] == 2.5
assert df.n.sort_values().tolist() == [1.5, 2.0, 3.0]
assert df.query("n>1.5").shape == (2, 2)
print("Core runs with pandas imports blocked")
