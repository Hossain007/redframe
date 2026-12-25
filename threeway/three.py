"""Benchmark pandas, RedFrame and Polars on the same numeric data."""
import argparse,os
parser=argparse.ArgumentParser()
parser.add_argument("--threads",type=int,default=1)
parser.add_argument("--pairs",type=int,default=12)
parser.add_argument("--rows",type=int,nargs="+",default=[10000,1000000])
parser.add_argument("--missing",type=float,nargs="+",default=[0,.1])
parser.add_argument("--output",default="head-to-head.json")
parser.add_argument("--only",nargs="+")
parser.add_argument("--seed",type=int,default=12)
args=parser.parse_args()
assert args.pairs>=6 and args.pairs%6==0 and 1<=args.threads<=32
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
os.environ["POLARS_MAX_THREADS"]=os.environ["REDFRAME_THREADS"]=str(args.threads)
from pathlib import Path
import platform,json,gc,time,statistics
import polars as pl
from verify import dataset, pd, np, rf
assert pl.thread_pool_size()==args.threads==rf._workers
print("RedFrame",rf.__file__,"Polars",pl.__version__,"threads",pl.thread_pool_size(),flush=True)
meta=dict(threads=args.threads,seed=args.seed,polars=pl.__version__,pandas=pd.__version__,numpy=np.__version__,
    redframe="0.5.0",python=platform.python_version(),cpu=next(line.split(":",1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),runs=[])

def cases(n,missing):
    data=dataset(n,seed=args.seed,missing=missing)
    right=dict(k=np.arange(1000,dtype=float),z=np.arange(1000,dtype=float)*2)
    a=rf.DataFrame(data)
    b=pl.DataFrame(data,nan_to_null=True)
    c=pd.DataFrame(data)
    ar,br,cr=rf.DataFrame(right),pl.DataFrame(right),pd.DataFrame(right)
    assert b["x"].null_count()==np.isnan(data["x"]).sum()
    assert b["x"].n_chunks()==1
    base=[
        ("sum",lambda f:f["x"].sum(),lambda:b["x"].sum()),
        ("mean",lambda f:f["x"].mean(),lambda:b["x"].mean()),
        ("std",lambda f:f["x"].std(),lambda:b["x"].std(ddof=1)),
        ("fillna",lambda f:f["x"].fillna(0.),lambda:b["x"].fill_null(0.)),
        ("cumsum",lambda f:f["x"].cumsum(),lambda:b["x"].cum_sum()),
        ("rolling mean",lambda f:f["x"].rolling(64,1).mean(),lambda:b["x"].rolling_mean(64,min_samples=1)),
        ("filter",lambda f:f[f["x"]>0],lambda:b.filter(pl.col("x")>0)),
        ("group sum",lambda f:f.groupby("k")["x"].sum(),lambda:b.group_by("k").agg(pl.col("x").sum()).sort("k")),
        ("left merge",lambda f:f.merge(cr if f is c else ar,on="k",how="left"),lambda:b.join(br,on="k",how="left",maintain_order="left")),
        ("stable sort",lambda f:f.sort_values("x",kind="stable"),lambda:b.sort("x",maintain_order=True,nulls_last=True))]
    if n==1000000 and missing==.1:
        base+=[
            ("boolean mask",lambda f:f[f["x"]>0],lambda:b.filter(b["x"]>0)),
            ("vector addition",lambda f:f["x"]+f["y"],lambda:b["x"]+b["y"]),
            ("pairwise Pearson",lambda f:f["x"].corr(f["y"]),lambda:b.select(pl.corr("x","y")).item()),
            ("rolling stdev",lambda f:f["x"].rolling(64,1).std(),lambda:b["x"].rolling_std(64,min_samples=1,ddof=1)),
            ("average rank",lambda f:f["x"].rank(),lambda:b["x"].rank(method="average")),
            ("exponential mean",lambda f:f["x"].ewm(alpha=.3).mean(),lambda:b["x"].ewm_mean(alpha=.3,adjust=True,ignore_nulls=False).forward_fill()),
            ("two-column group sum",lambda f:f.groupby("k")[["x","y"]].sum(),lambda:b.group_by("k").agg(pl.col("x","y").sum()).sort("k"))]
    for name,fn,pol in base:
        if args.only and name not in args.only:continue
        red=(lambda:a.filter_rows("x",">",0)) if name=="filter" else (lambda:fn(a))
        expected=fn(c)
        def validate(result):
            if name in ("group sum","two-column group sum"):
                val=expected.reset_index()
                if not isinstance(result,pl.DataFrame):result=result.reset_index()
            else:val=expected
            if isinstance(val,pd.DataFrame):
                assert list(result.columns)==list(val.columns)
                for k in val:
                    np.testing.assert_allclose(result[k].to_numpy(),val[k].to_numpy(),atol=1e-10,rtol=1e-10,equal_nan=True)
            elif isinstance(val,pd.Series):
                np.testing.assert_allclose(result.to_numpy(),val.to_numpy(),atol=1e-10,rtol=1e-10,equal_nan=True)
            else:np.testing.assert_allclose(result,val,atol=1e-10,rtol=1e-10,equal_nan=True)
        validate(red());validate(pol())
        del expected
        funcs=(lambda:fn(c),red,pol)
        for f in funcs:f()
        gc.collect()
        samples=[[],[],[]]
        orders=list(__import__("itertools").permutations(range(3)))
        for j in range(args.pairs):
            for i in orders[j%6]:
                f=funcs[i]
                t=time.perf_counter_ns()
                out=f()
                elapsed=(time.perf_counter_ns()-t)/1e6
                del out
                samples[i].append(elapsed)
        z,x,y=map(statistics.median,samples)
        print(n,missing,name,round(x,4),round(y,4),round(y/x,3),flush=True)
        meta["runs"].append(dict(pandas_ms=z,pandas_samples=samples[0],case=name,rows=n,nan_fraction=missing,redframe_ms=x,polars_ms=y,ratio=y/x,redframe_samples=samples[1],polars_samples=samples[2]))
        Path(args.output).write_text(json.dumps(meta,indent=2))
for n in args.rows:
    for m in args.missing:cases(n,m)
