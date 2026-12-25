import redframe as rf, pandas as pd, tempfile
from pathlib import Path
from verify import same

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "data.h5"
    raw = dict(x=[1, 2], y=[3.5, 4.2])
    a, b = rf.DataFrame(raw), pd.DataFrame(raw)
    a.to_hdf(p, "frame")
    same(a, pd.read_hdf(p, "frame"))
    b.to_hdf(p, key="reference")
    same(rf.read_hdf(p, "reference"), b)
    print("Numeric HDF cross-read passed")
