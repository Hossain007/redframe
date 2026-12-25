"""Run selected pandas 2.2.3 modules, rerouting the objects under test.

Assertions still use pandas testing helpers. Convert RedFrame results to
pandas at assertion time, retaining labels, names, order and stored values.
"""
from pathlib import Path
import tempfile,sys,subprocess,os

modules = {
    'series/methods': 'size is_unique is_monotonic nunique item cov_corr dtypes autocorr head_tail pop repeat between to_dict count add_prefix_suffix round searchsorted diff case_when rename_axis duplicated truncate clip',
    'frame/methods': 'size head_tail add_prefix_suffix isetitem round',
}
root=Path(sys.argv[1])/'pandas/tests'
with tempfile.TemporaryDirectory() as d:
    for kind,tests in modules.items():
        for name in tests.split():
            text=(root/kind/f'test_{name}.py').read_text()
            adjusted=(text.replace('from pandas import','from redframe import')
                      .replace('import pandas as pd','import redframe as pd')
                      .replace('import pandas._testing as tm','import assertions as tm'))
            (Path(d)/f"test_{kind.replace('/','_')}_{name}.py").write_text(adjusted)
    (Path(d)/'conftest.py').write_text("""
import numpy as np
import pytest
import redframe as rf
@pytest.fixture(params=["first","last",False])
def keep(request):
    return request.param
@pytest.fixture(params=[None, np.nan, rf.NA, rf.NaT],ids=["None","nan","NA","NaT"])
def nulls_fixture(request):
    return request.param
@pytest.fixture(params=["Int8","Int16","Int32","Int64","UInt8","UInt16","UInt32","UInt64","Float32","Float64"])
def any_numeric_ea_dtype(request):
    return request.param
@pytest.fixture(params=["s", "ms", "us", "ns"])
def unit(request):
    return request.param
@pytest.fixture(params=["float16", "float32", "float64"])
def any_float_dtype(request):
    return request.param
@pytest.fixture(params=[rf.Series, rf.DataFrame])
def frame_or_series(request):
    return request.param
@pytest.fixture(params=[rf.RangeIndex(10), rf.Index(list("abcdefghij")), rf.date_range("2020-01-01",periods=10)])
def index(request):
    return request.param
@pytest.fixture
def float_frame():
    return rf.DataFrame(np.random.default_rng(42).standard_normal((30,4)),columns=list("ABCD"))
@pytest.fixture
def datetime_series():
    return rf.Series(np.random.default_rng(42).standard_normal(30),index=rf.date_range('2000-01-01',periods=30),name='ts')
@pytest.fixture
def string_series():
    return rf.Series(np.random.default_rng(42).standard_normal(30),index=['key'+str(k) for k in range(30)])
""")
    (Path(d)/'assertions.py').write_text("""
import pandas as pd
import redframe as rf
import pandas._testing as real

def convert(x):
    if isinstance(x,rf.MultiIndex):
        return pd.MultiIndex.from_tuples(list(x),names=x.names)
    if isinstance(x,rf.Index):
        return pd.Index(x.values,name=x.name)
    if isinstance(x,rf.Series):
        return pd.Series(x.values,index=convert(x.index),name=x.name,dtype=str(x.dtype) if x._nullable else None)
    if isinstance(x,rf.DataFrame):
        result = pd.DataFrame({i:convert(s).array for i,(_,s) in enumerate(x.items())},index=convert(x.index))
        result.columns = convert(x.columns)
        return result
    return x

def __getattr__(name):
    method=getattr(real,name)
    if name in ('assert_frame_equal','assert_series_equal','assert_index_equal','assert_almost_equal','assert_equal'):
        return lambda x,y,*a,**kw:method(convert(x),convert(y),*a,**kw)
    return method
""")
    env=dict(os.environ)
    env['PYTHONPATH']=str(Path(__file__).parent.resolve())+os.pathsep+str(d)+os.pathsep+env.get('PYTHONPATH','')
    sys.exit(subprocess.call([sys.executable,'-m','pytest','-q','--tb=short',d],env=env))
