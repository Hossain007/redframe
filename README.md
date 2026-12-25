# RedFrame

I built RedFrame with **GPT 6.3 Astra** to try [Blood](https://github.com/anomalyco/blood), a new programming language. I wanted to see how fast a DataFrame library built with Blood could run on the kinds of operations I normally use pandas for. Once I had a working version, I added Polars to the comparison.

RedFrame 0.5.0 has a pandas-style Python interface. Blood handles numeric operations such as rolling statistics, sorting, grouping and joins. NumPy stores the columns and performs some calculations. A small [C extension](bridge.c) passes arrays to Blood, schedules work across CPU threads and reuses released memory.

## Benchmark results

On this machine, **RedFrame was fastest in 42 of 47 cases**. Polars won the four sum and mean tests at one million rows. Pandas won vector addition.

For example, sorting a million rows with 10% missing values took 57 ms in RedFrame, 109 ms in Polars and 232 ms in pandas. On the same data, Polars computed the mean in 0.42 ms compared with RedFrame's 0.57 ms.

These timings cover operations on tables already in memory. They exclude loading and constructing the tables. That matters for operations like filling missing values. RedFrame counts missing values when it copies input columns, so it can share an existing column when there is nothing to fill.

### How to read the table

Times are in **milliseconds**. The fastest median in each row is **bold**. Missing values are in column `x` only. The table shows target rates.

| # | Operation | Rows | Missing | pandas 2.2.3 | RedFrame 0.5.0 | Polars 2.2.0 |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Sum | 10,000 | 0% | 0.0170 | **0.0021** | 0.0026 |
| 2 | Mean | 10,000 | 0% | 0.0173 | **0.0021** | 0.0022 |
| 3 | Standard deviation | 10,000 | 0% | 0.0435 | **0.0050** | 0.0071 |
| 4 | Fill missing values | 10,000 | 0% | 0.0946 | **0.0112** | 0.2143 |
| 5 | Cumulative sum | 10,000 | 0% | 0.1407 | **0.0421** | 0.1499 |
| 6 | Rolling mean | 10,000 | 0% | 0.2876 | **0.1034** | 0.1868 |
| 7 | Filter | 10,000 | 0% | 0.3415 | **0.1505** | 0.3656 |
| 8 | Group sum | 10,000 | 0% | 1.1163 | **0.2435** | 8.9402 |
| 9 | Left join | 10,000 | 0% | 2.1684 | **0.3719** | 4.1924 |
| 10 | Stable sort | 10,000 | 0% | 1.5678 | **0.5437** | 3.2484 |
| 11 | Sum | 10,000 | 10% | 0.0252 | **0.0031** | 0.0038 |
| 12 | Mean | 10,000 | 10% | 0.0261 | **0.0027** | 0.0039 |
| 13 | Standard deviation | 10,000 | 10% | 0.0719 | **0.0056** | 0.0157 |
| 14 | Fill missing values | 10,000 | 10% | 0.2177 | **0.0597** | 0.3726 |
| 15 | Cumulative sum | 10,000 | 10% | 0.1604 | **0.0545** | 0.1725 |
| 16 | Rolling mean | 10,000 | 10% | 0.3053 | **0.1416** | 0.2014 |
| 17 | Filter | 10,000 | 10% | 0.3812 | **0.1488** | 0.5781 |
| 18 | Group sum | 10,000 | 10% | 1.2665 | **0.2225** | 8.4606 |
| 19 | Left join | 10,000 | 10% | 2.7841 | **0.3245** | 6.7889 |
| 20 | Stable sort | 10,000 | 10% | 2.2802 | **0.4885** | 4.1426 |
| 21 | Sum | 1,000,000 | 0% | 1.022 | 0.536 | **0.325** |
| 22 | Mean | 1,000,000 | 0% | 1.351 | 0.539 | **0.333** |
| 23 | Standard deviation | 1,000,000 | 0% | 8.319 | **0.612** | 0.699 |
| 24 | Fill missing values | 1,000,000 | 0% | 1.802 | **0.031** | 1.093 |
| 25 | Cumulative sum | 1,000,000 | 0% | 6.153 | **1.087** | 5.567 |
| 26 | Rolling mean | 1,000,000 | 0% | 20.950 | **8.667** | 11.377 |
| 27 | Filter | 1,000,000 | 0% | 7.513 | **4.526** | 9.792 |
| 28 | Group sum | 1,000,000 | 0% | 22.940 | **3.307** | 42.421 |
| 29 | Left join | 1,000,000 | 0% | 72.784 | **11.982** | 40.854 |
| 30 | Stable sort | 1,000,000 | 0% | 253.763 | **78.093** | 101.436 |
| 31 | Sum | 1,000,000 | 10% | 3.290 | 0.493 | **0.415** |
| 32 | Mean | 1,000,000 | 10% | 5.093 | 0.567 | **0.423** |
| 33 | Standard deviation | 1,000,000 | 10% | 9.170 | **0.625** | 1.483 |
| 34 | Fill missing values | 1,000,000 | 10% | 3.841 | **1.217** | 2.590 |
| 35 | Cumulative sum | 1,000,000 | 10% | 10.491 | **2.123** | 7.323 |
| 36 | Rolling mean | 1,000,000 | 10% | 20.534 | **8.967** | 14.123 |
| 37 | Filter | 1,000,000 | 10% | 7.615 | **4.108** | 10.309 |
| 38 | Group sum | 1,000,000 | 10% | 17.920 | **4.055** | 51.167 |
| 39 | Left join | 1,000,000 | 10% | 69.329 | **9.058** | 38.590 |
| 40 | Stable sort | 1,000,000 | 10% | 231.993 | **57.065** | 108.738 |
| 41 | Boolean mask | 1,000,000 | 10% | 6.345 | **4.010** | 4.571 |
| 42 | Vector addition | 1,000,000 | 10% | **1.545** | 1.691 | 1.631 |
| 43 | Pearson correlation | 1,000,000 | 10% | 13.332 | **3.445** | 5.178 |
| 44 | Rolling standard deviation | 1,000,000 | 10% | 29.854 | **10.459** | 29.036 |
| 45 | Average rank | 1,000,000 | 10% | 227.262 | **86.176** | 138.233 |
| 46 | Exponential mean | 1,000,000 | 10% | 10.197 | **3.318** | 16.810 |
| 47 | Two-column group sum | 1,000,000 | 10% | 23.315 | **8.031** | 58.301 |

[Full precision CSV](threeway/results.csv) · Raw timings for seeds [12](threeway/12.json), [73](threeway/73.json) and [319](threeway/319.json)

### Method

- AMD EPYC 9V74, Linux x86-64, Python 3.12.16, NumPy 2.3.5 and Blood 0.0.21.
- RedFrame and Polars had an eight-thread limit. BLAS, OpenMP and NumExpr were limited to one thread. Pandas used its usual execution model under those settings.
- Each library ran 12 times per seed after a correctness check and warmup. Each of the six possible execution orders occurred twice. Each cell is the median of the three per-seed medians.
- The [input generator](verify.py) creates two normally distributed float64 columns and a numeric key drawn from 1,000 possible values. Polars converts NaNs to nulls during setup. The left join uses a unique lookup table. Rolling windows span 64 rows.
- The [benchmark](threeway/three.py) checks values, missing positions, column names for tables and row order against pandas. Numeric comparisons use absolute and relative tolerances of 1e-10. Exact dtypes and index metadata are outside this check.
- Filter uses a dedicated RedFrame predicate and a Polars expression. Boolean mask uses an explicit comparison. The suite counts each as a separate case.

This is a small synthetic benchmark. Hardware, data distribution and thread scheduling can change the ranking, especially for short operations. It does not measure string-heavy workloads, lazy query planning, streaming, file scans or peak memory.

## Build and run

The tested setup uses Linux x86-64, CPython 3.12 with development headers, GCC and [Blood 0.0.21](https://github.com/anomalyco/blood) on PATH. The build uses Blood's normal compiler when Clang is present. The Linux fallback uses libLLVM-19.so and GCC.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 polars==2.2.0
sh build.sh
python isolated.py
```

```python
import redframe as rf

df = rf.DataFrame({"team": [1., 2., 1.], "score": [3., 5., 7.]})
print(df.groupby("team")["score"].sum())
```

Run the 47 comparisons with `sh benchmark.sh`. The script saves your timings and CSV in `local-results/` and leaves the published results intact. For ordinary use, RedFrame defaults to one worker. Set `REDFRAME_THREADS=8` before importing it to enable parallel operations.

## Tests and limitations

```sh
python -m pip install -r requirements-test.txt
BLOOD_NO_VERDICT_CACHE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 sh check.sh
```

RedFrame is experimental. It implements a subset of pandas behavior. Known gaps include extension types, timezone transitions, duplicate column handling and advanced MultiIndex selection. Floating-point reductions can differ in their last digits. The native adapter may retain up to 128 MiB of released buffers.

The [reference tests](reference/) come from [pandas 2.2.3](https://github.com/pandas-dev/pandas/tree/v2.2.3) under the [pandas BSD license](reference/LICENSE). The [test runner](upstream.py) adapts selected cases for RedFrame.
