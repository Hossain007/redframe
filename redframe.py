"""Columnar data frames using native Blood kernels and NumPy storage."""

import ctypes as c
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path
import numpy as np

_lib = c.CDLL(str(Path(__file__).with_name("librf.so")))
try:
    import _rfbridge as _native
except ImportError:
    _native = None
_U, _D = c.c_uint64, c.c_double
for name, signature, result in [
    ("round_time","auu",_U),
    ("group_stats","aaaaauu",None),
    ("group_scan","aaaaaauu",None),
    ("group_pos","aaau",None),
    ("logic","aaau",None),
    ("nonzero", "aa", _U),
    ("fixed_variance","aauuuu",None),
    ("variance", "aaaauuu", None),
    ("range_sum", "aaaauu", None),
    ("extrema", "aaaaauu", None),
    ("bounds", "aaauuu", None),
    ("asof64", "aaauuu", None),
    ("bins", "aaauu", None),
    ("moment", "au", _D),
    ("rank_pack", "aaaaauuuuu", None),
    ("rank_unpack", "aaauuu", None),
    ("radix_split", "aaauu", None),
    ("radix_plan", "aau", _U),
    ("radix_finish", "aaaaaaaauuu", None),
    ("radix", "aaaaau", None),
    ("rank", "aaauu", None),
    ("fast_corr","aaa",None),
    ("compact_three","aaaaaaaau",_U),
    ("mask_indices","aau",_U),
    ("corr_block","aaa",None),
    ("corr", "aauuu", _D),
    ("ewm", "aaduuu", None),
    ("scan", "aau", None),
    ("asof", "aaauud", None),
    ("chain", "aaaaau", _U),
    ("pairs", "aaaaaau", None),
    ("duplicates", "aaau", None),
    ("csv", "aauu", _U),
    ("binary", "aaau", None),
    ("fill", "aauu", None),
    ("stats", "aauuuu", None),
    ("reduce", "au", _D),
    ("window", "aauuu", None),
    ("dense_sum", "aaaa", _U),
    ("sum_by_key", "aaa", None),
    ("group", "aaaau", None),
    ("keys", "aa", _U),
    ("map", "aaud", None),
    ("select", "aaud", _U),
    ("take_pair", "aaaaa", None),
    ("take", "aaa", None),
    ("sort", "aaau", None),
    ("match", "aaaa", _U),
    ("left_table", "aaaad", _U),
    ("left_values", "aaad", None),
]:
    fn = getattr(_lib, "rf_" + name)
    fn.argtypes = [
        t
        for ch in signature
        for t in {"a": [c.c_void_p, c.c_size_t], "u": [_U], "d": [_D]}[ch]
    ]
    fn.restype = result

_BUFFER_TYPES = {
    "round_time": "Q",
    "reduce": "d",
    "map": "dd",
    "window": "dd",
    "stats": "dd",
    "fixed_variance":"dd",
    "variance": "dQQd",
    "range_sum": "dQQd",
    "extrema": "dQQQd",
    "bounds": "QQQ",
    "asof64": "QQQ",
    "group_stats":"ddddQ",
    "group_scan":"ddddBd",
    "group_pos":"dQd",
    "logic":"BBB",
    "nonzero": "BQ",
    "take_pair": "ddQdd",
    "take": "dQd",
    "select": "dQ",
    "sort": "dQQ",
    "rank_pack": "dQQQQ",
    "rank_unpack": "QQd",
    "radix_split": "dQQ",
    "radix_plan": "QQ",
    "radix_finish": "dQQQQQQQ",
    "radix": "dQQQQ",
    "match": "ddQQ",
    "left_table": "ddBd",
    "left_values": "ddd",
    "dense_sum": "ddBd",
    "sum_by_key": "ddd",
    "group": "dddQ",
    "keys": "dB",
    "fast_corr":"ddd",
    "compact_three":"BQdddddd",
    "mask_indices":"BQ",
    "corr_block":"ddd",
    "corr": "dd",
    "scan": "dd",
    "moment": "d",
    "ewm": "dd",
    "rank": "dQd",
    "binary": "ddd",
    "asof": "ddQ",
    "bins": "ddq",
    "fill": "dd",
    "chain": "QQQQB",
    "pairs": "QQQBQQ",
    "csv": "BB",
    "duplicates": "QQB",
}
_BUFFER_TYPES = {
    k: tuple(np.dtype(ch) for ch in v) for k, v in _BUFFER_TYPES.items()}


# Serial by default. Only pointwise work on independent contiguous slices
# may be submitted. No reductions or recurrences cross worker boundaries.
_workers = int(os.environ.get("REDFRAME_THREADS","1"))
if not 1 <= _workers <= 32:
    raise ValueError("REDFRAME_THREADS must be between 1 and 32")
_pool = None
_pool_lock = Lock()

def _reset_pool():
    global _pool, _pool_lock
    _pool = None
    _pool_lock = Lock()

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool)

def _run_jobs(fn, jobs):
    """Run tasks with disjoint writes. Join every task even if one raises."""
    global _pool
    jobs = list(jobs)
    if _workers == 1 or len(jobs) < 2:
        return [fn(job) for job in jobs]
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(_workers-1, thread_name_prefix="RedFrame")
    futures = [_pool.submit(fn, job) for job in jobs[1:]]
    try:
        first = fn(jobs[0])
    finally:
        from concurrent.futures import wait
        wait(futures)
    return [first]+[f.result() for f in futures]


def _partitions(n, minimum=131072):
    width = max(minimum, ((n+_workers-1)//_workers+7)//8*8)
    return [(lo, min(lo+width,n)) for lo in range(0,n,width)]


def _parallel(name, arrays, *scalars):
    n = len(arrays[0])
    if any(len(v)!=n for v in arrays):
        raise ValueError("Unequal array lengths")
    def run(job):
        lo,hi=job
        _call(name, *(v[lo:hi] for v in arrays), *scalars)
    _run_jobs(run,_partitions(n,262144))


def _fixed_windows(name, x, width, *args):
    # Precede each chunk by the preceding width-1 samples. The kernel
    # never reads another worker's output and the warmup rows are discarded.
    y = np.empty(len(x))
    if _workers == 1 or len(x) < 262144 or width > 4096:
        _call(name,x,y,width,*args)
        return y
    def run(bounds):
        lo,hi=bounds
        start=max(0,lo-width+1)
        if start==lo:
            _call(name,x[lo:hi],y[lo:hi],width,*args)
        else:
            local=np.empty(hi-start)
            _call(name,x[start:hi],local,width,*args)
            y[lo:hi]=local[lo-start:]
    _run_jobs(run,_partitions(len(x)))
    return y


def _gather_into(inputs,indices,outputs):
    def run(bounds):
        lo,hi=bounds
        key = "take_pair" if len(inputs)==2 else "take"
        _call(key,*inputs,indices[lo:hi],*(v[lo:hi] for v in outputs))
    if _workers > 1 and len(indices)>=393216:
        _run_jobs(run,_partitions(len(indices),196608))
    else:
        run((0,len(indices)))


def _call(name, *args):
    for pos, dtype in enumerate(_BUFFER_TYPES[name]):
        if not isinstance(args[pos], np.ndarray) or args[pos].dtype != dtype:
            raise TypeError(f"Wrong buffer type in {name}, argument {pos}")
    flat = []
    for arg in args:
        if isinstance(arg, np.ndarray):
            if arg.ndim != 1 or not arg.flags.c_contiguous or not arg.flags.aligned:
                raise ValueError("Expected contiguous aligned vector")
            flat.extend((arg.ctypes.data, len(arg)))
        else:
            flat.append(arg)
    result = getattr(_lib, "rf_" + name)(*flat)
    code = _lib.blood_last_trap_code()
    if code:
        raise RuntimeError(f"Blood trap {code} during {name}")
    return result


import csv, io, re, json, operator
from collections import Counter
from datetime import datetime
from itertools import product

NA = None
NaT = np.datetime64("NaT")
_NULL = object()


def _na(v):
    return (
        v is None
        or isinstance(v, (float, np.floating))
        and (np.isnan(v) or (_SETTINGS.get()["mode.use_inf_as_na"] and np.isinf(v)))
        or isinstance(v, (np.datetime64, np.timedelta64))
        and np.isnat(v)
    )


def _key(v):
    return tuple(map(_key, v)) if isinstance(v, tuple) else (_NULL if _na(v) else v)


def _orderkey(v):
    if isinstance(v, tuple):
        return tuple(map(_orderkey, v))
    return (_na(v), None if _na(v) else v)


def _list(v):
    return v if isinstance(v, list) else [v]


def _obj(seq):
    a = np.empty(len(seq), object)
    a[:] = seq
    return a


def _array(v, dtype=None):
    if isinstance(v, (Series, Index)):
        v = v.values
    if not isinstance(v, (np.ndarray, list, tuple, range)):
        v = list(v)
    if dtype is None and not isinstance(v, np.ndarray):
        if any(isinstance(i, (bool, np.bool_)) for i in v) and not all(isinstance(i, (bool, np.bool_)) for i in v):
            return _obj(v)
        if any(isinstance(i, (tuple, list)) for i in v):
            return _obj(v)
        if (
            any(i is None for i in v)
            and any(i is not None for i in v)
            and all(i is None or isinstance(i, (float, int, np.number)) for i in v)
        ):
            dtype = float
    if dtype in ("string", "category"):
        dtype = object
    a = np.asarray(v, dtype=dtype)
    if a.dtype.kind in "US":
        a = np.asarray(v, object)
    if a.ndim != 1:
        raise ValueError("Expected 1-dimensional column")
    return np.require(a, requirements=["C", "A"])


def _mask(x):
    if x.dtype.kind in "fc":
        return ~np.isfinite(x) if _SETTINGS.get()["mode.use_inf_as_na"] else np.isnan(x)
    if x.dtype.kind in "mM":
        return np.isnat(x)
    if x.dtype.kind == "O":
        return np.fromiter(map(_na, x), bool, len(x))
    return np.zeros(len(x), bool)


def isna(x):
    if isinstance(x, (Series, DataFrame)):
        return x.isna()
    if isinstance(x, (list, np.ndarray, Index)):
        return _mask(_array(x))
    return _na(x)


def notna(x):
    return (
        np.logical_not(isna(x)) if not isinstance(x, (Series, DataFrame)) else x.notna()
    )


isnull = isna
notnull = notna


def _take(x, idx):
    idx = np.ascontiguousarray(idx, dtype="uint64")
    if x.dtype == np.float64:
        y = np.empty(len(idx))
        _call("take", x, idx, y)
        return y
    valid = idx < len(x)
    if valid.all():
        return x[idx]
    kind = x.dtype.kind
    y = np.full(
        len(idx),
        NaT if kind in "Mm" else np.nan,
        dtype=x.dtype if kind in "Mmf" else (object if kind in "Ob" else float),
    )
    y[valid] = x[idx[valid]]
    return y


def _parallel_order(x, ix, desc, method=None):
    n = len(x)
    workers = min(_workers, n // 65536)
    width = (n+workers-1)//workers
    rows = np.empty(n, np.uint64)
    ends = np.empty((workers, 65537), np.uint64)

    def split(worker):
        start = worker*width
        stripe = slice(start, start+width)
        _call("radix_split", x[stripe], rows[stripe], ends[worker], start, desc)

    _run_jobs(split, list(range(workers)))
    # Assign whole buckets to tasks without splitting ties.
    parts = 2*workers
    plan = np.empty(parts*3, np.uint64)
    offsets = ends.ravel()
    length = _call("radix_plan", offsets, plan, (n+parts-1)//parts)
    jobs = []
    first = start = 0
    for last, count, size in plan[:length].reshape(-1, 3).tolist():
        jobs.append((first, last, start, count, size))
        first, start = last, start+count

    if method is not None:
        packed = np.empty(n, np.uint64)
        dest = np.empty((len(jobs), workers), np.uint64)

    def finish(job):
        task, (first, last, start, count, size) = job
        scratch = np.empty((3, max(1, size)), np.uint64)
        _call("radix_finish", x, rows, offsets, ix[start:start+count].view(np.uint64),
              *scratch, np.empty(1536, np.uint64), first, last, desc)

        if method is not None:
            _call("rank_pack", x, ix[start:start+count].view(np.uint64), offsets,
                  packed[start:start+count], dest[task], first, last, start, width, method)

    _run_jobs(finish, sorted(enumerate(jobs), key=lambda job: -job[1][3]))
    if method is not None:
        def unpack(worker):
            start = worker*width
            _call("rank_unpack", packed, dest.ravel(), ix[start:start+width],
                  worker, workers, start)
        _run_jobs(unpack, list(range(workers)))


def _codes(seq, lookup=None):
    if lookup is None:
        lookup = {}
    return np.fromiter(
        (lookup.setdefault(_key(v), len(lookup)) for v in seq), np.uint64, len(seq)
    )


def _duplicates(seq, keep):
    ix = _codes(seq)
    mask = np.empty(len(ix), np.uint8)
    _call(
        "duplicates",
        ix,
        np.zeros(len(ix), np.uint64),
        mask,
        {"first": 0, "last": 1, False: 2}[keep],
    )
    return mask.view(bool)


class Index:
    def __init__(self, data, dtype=None, name=None):
        self.values = _array(data, dtype)
        self.name = name
        self.names = [name]

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, k):
        v = self.values[k]
        if isinstance(k, (int, np.integer)):
            return _box(v)
        return self._new(v)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype, copy=copy)

    def __repr__(self):
        return f"Index({self.tolist()!r})"

    def _new(self, v):
        return Index(v, name=self.name)

    def item(self):
        if len(self) != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        return _box(self.values[0])

    def astype(self, dtype):
        return Index(self.values.astype(dtype), name=self.name)

    def tolist(self):
        return self.values.tolist()

    to_list = tolist

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def is_unique(self):
        return not self.duplicated().any()

    @property
    def has_duplicates(self):
        return not self.is_unique

    def duplicated(self, keep="first"):
        return _duplicates(self, keep)

    def unique(self):
        return self[~self.duplicated()]

    def equals(self, other):
        if self is other:
            return True
        if isinstance(self, RangeIndex) and isinstance(other, RangeIndex):
            return range(self.start, self.stop, self.step) == range(
                other.start, other.stop, other.step
            )
        if (
            isinstance(other, Index)
            and self.dtype == other.dtype
            and self.dtype.kind in "biufmM"
        ):
            return np.array_equal(self.values, other.values, equal_nan=True)
        return len(self) == len(other) and all(
            _key(x) == _key(y) for x, y in zip(self, other)
        )

    def get_loc(self, label):
        hits = [i for i, x in enumerate(self) if _key(x) == _key(label)]
        if not hits:
            raise KeyError(label)
        if len(hits) == 1:
            return hits[0]
        return np.isin(np.arange(len(self)), hits)

    def get_indexer(self, other):
        loc = {_key(v): i for i, v in enumerate(self)}
        if len(loc) != len(self):
            raise ValueError("Duplicate index")
        return np.array([loc.get(_key(v), -1) for v in other], np.int64)

    def isin(self, values):
        return np.isin(self.values, values)

    def get_level_values(self, level):
        if level not in (0, -1, self.name):
            raise KeyError(level)
        return self

    @property
    def T(self):
        return self

    def transpose(self):
        return self

    @property
    def array(self):
        return self.values

    @property
    def nbytes(self):
        return self.values.nbytes

    @property
    def size(self):
        return len(self)

    @property
    def shape(self):
        return (len(self),)

    @property
    def ndim(self):
        return 1

    @property
    def nlevels(self):
        return 1

    @property
    def empty(self):
        return len(self) == 0

    @property
    def hasnans(self):
        return bool(self.isna().any())

    @property
    def is_monotonic_increasing(self):
        return not self.hasnans and all(u <= v for u, v in zip(self, self[1:]))

    @property
    def is_monotonic_decreasing(self):
        return not self.hasnans and all(u >= v for u, v in zip(self, self[1:]))

    @property
    def inferred_type(self):
        if not len(self):
            return "empty"
        if self.dtype.kind == "O":
            if all(isinstance(v, str) for v in self):
                return "string"
            return "mixed"
        return {
            "i": "integer",
            "u": "integer",
            "f": "floating",
            "b": "boolean",
            "M": "datetime64",
            "m": "timedelta64",
        }.get(self.dtype.kind, "mixed")

    def is_boolean(self):
        return self.dtype.kind == "b"

    def is_categorical(self):
        return isinstance(self, CategoricalIndex)

    def is_integer(self):
        return self.dtype.kind in "iu"

    holds_integer = is_integer

    def is_object(self):
        return self.dtype.kind == "O"

    def is_floating(self):
        return self.dtype.kind == "f"

    def is_numeric(self):
        return self.dtype.kind in "iufc"

    def is_interval(self):
        return isinstance(self, IntervalIndex)

    def is_(self, other):
        return self is other or isinstance(other, Index) and self.values is other.values

    def identical(self, other):
        return (
            type(self) == type(other)
            and self.names == other.names
            and self.dtype == other.dtype
            and self.equals(other)
        )

    def isna(self):
        return _mask(self.values)

    isnull = isna

    def notna(self):
        return ~self.isna()

    notnull = notna

    def dropna(self):
        return self[self.notna()]

    def fillna(self, value):
        return self._new(Series(self.values).fillna(value).values)

    def where(self, cond, other=np.nan):
        return self._new(np.where(cond, self.values, other))

    def putmask(self, mask, value):
        return self.where(~np.asarray(mask), value)

    def drop_duplicates(self, keep="first"):
        return self[~self.duplicated(keep)]

    def nunique(self, dropna=True):
        return len((self.dropna() if dropna else self).unique())

    def factorize(self, sort=False):
        return factorize(self, sort)

    def value_counts(self, **kwargs):
        return Series(self.values, name=self.name).value_counts(**kwargs)

    def min(self):
        return Series(self.values).min()

    def max(self):
        return Series(self.values).max()

    def any(self):
        return self.values.any()

    def all(self):
        return self.values.all()

    def argmax(self):
        return np.nanargmax(self.values)

    def argmin(self):
        return np.nanargmin(self.values)

    def argsort(self, kind="quicksort"):
        return self.values.argsort(kind=kind)

    def round(self, decimals=0):
        return self._new(self.values.round(decimals))

    def diff(self, periods=1):
        return Index(Series(self.values).diff(periods).values, name=self.name)

    def copy(self, name=None, deep=False):
        result = self._new(self.values.copy() if deep else self.values)
        return result if name is None else result.rename(name)

    def view(self, dtype=None):
        return self.copy() if dtype is None else self.values.view(dtype)

    def ravel(self, order="C"):
        return self._new(self.values.ravel(order))

    def rename(self, name):
        if isinstance(self, MultiIndex):
            return MultiIndex.from_tuples(self, name)
        return Index(self.values, name=name)

    def set_names(self, names, level=None):
        out = list(self.names)
        if level is None:
            out = _list(names)
        else:
            for k, v in zip(_list(level), _list(names), strict=True):
                out[k if isinstance(k, int) else out.index(k)] = v
        if len(out) != self.nlevels:
            raise ValueError("Invalid name count")
        return self.rename(out if self.nlevels > 1 else out[0])

    def append(self, other):
        parts = other if isinstance(other, list) else [other]
        return self._new(np.concatenate([self.values] + [x.values for x in parts]))

    def delete(self, loc):
        return self._new(np.delete(self.values, loc))

    def insert(self, loc, item):
        data = list(self)
        data.insert(loc, item)
        return self._new(data)

    def take(self, indices):
        return self._new(self.values.take(indices))

    def repeat(self, repeats):
        return self._new(self.values.repeat(repeats))

    def drop(self, labels, errors="raise"):
        keys = set(map(_key, _list(labels)))
        if errors == "raise" and keys - set(map(_key, self)):
            raise KeyError(labels)
        return self[np.array([_key(v) not in keys for v in self], bool)]

    def _setop(self, other, op, sort):
        a, b = {_key(v): v for v in self}, {_key(v): v for v in other}
        if op == "union":
            counts = Counter(map(_key, self)) | Counter(map(_key, other))
            result = [v for k, v in (a | b).items() for _ in range(counts[k])]
        elif op == "intersection":
            result = [v for k, v in a.items() if k in b]
        elif op == "difference":
            result = [v for k, v in a.items() if k not in b]
        else:
            result = [v for k, v in (a | b).items() if (k in a) != (k in b)]
        if sort is not False:
            try:
                result = sorted(result, key=_orderkey)
            except TypeError:
                if sort:
                    raise
        return self._new(result)

    def union(self, other, sort=None):
        return self._setop(other, "union", sort)

    def difference(self, other, sort=None):
        return self._setop(other, "difference", sort)

    def intersection(self, other, sort=False):
        return self._setop(other, "intersection", sort)

    def symmetric_difference(self, other, sort=None):
        return self._setop(other, "symmetric", sort)

    def join(self, other, how="left", return_indexers=False, sort=False):
        l, r = _join_indices(self, other, how)
        vals = [self[i] if i < len(self) else other[j] for i, j in zip(l, r)]
        if sort or how == "outer":
            ix = sorted(range(len(vals)), key=lambda i: _orderkey(vals[i]))
            l, r = l[ix], r[ix]
            vals = [vals[i] for i in ix]
        out = self._new(vals)
        if not return_indexers:
            return out
        return (
            out,
            np.where(l == len(self), -1, l.astype(int)),
            np.where(r == len(other), -1, r.astype(int)),
        )

    def get_indexer_non_unique(self, target):
        hits = {}
        for i, k in enumerate(self):
            hits.setdefault(_key(k), []).append(i)
        out = []
        missing = []
        for i, k in enumerate(target):
            if _key(k) not in hits:
                missing.append(i)
            out.extend(hits.get(_key(k), [-1]))
        return np.asarray(out, int), np.asarray(missing, int)

    def get_indexer_for(self, target):
        return self.get_indexer_non_unique(target)[0]

    def reindex(self, target):
        ix = target if isinstance(target, Index) else self._new(target)
        return ix, None if self.equals(ix) else self.get_indexer(ix)

    def searchsorted(self, value, side="left", sorter=None):
        return self.values.searchsorted(value, side, sorter=sorter)

    def asof(self, label):
        i = self.searchsorted(label, "right") - 1
        return self[i] if i >= 0 else np.nan

    def asof_locs(self, where, mask):
        ok = np.flatnonzero(mask)
        if not len(ok):
            return np.full(len(where), -1, int)
        ix = self.values[ok].searchsorted(where, "right") - 1
        return np.where(ix < 0, -1, ok[ix])

    def get_slice_bound(self, label, side):
        if self.is_monotonic_increasing:
            return int(self.searchsorted(label, side))
        loc = self.get_loc(label)
        if not isinstance(loc, int):
            raise KeyError(label)
        return loc + int(side == "right")

    def slice_locs(self, start=None, end=None):
        return 0 if start is None else self.get_slice_bound(start, "left"), (
            len(self) if end is None else self.get_slice_bound(end, "right")
        )

    def slice_indexer(self, start=None, end=None, step=None):
        return slice(*self.slice_locs(start, end), step)

    def groupby(self, values):
        out = {}
        for i, k in enumerate(values):
            if not _na(k):
                out.setdefault(k, []).append(i)
        return {k: self.take(v) for k, v in out.items()}

    def sort(self, *args, **kwargs):
        raise TypeError("An Index is immutable. Use sort_values.")

    def sort_values(self, return_indexer=False, ascending=True):
        ix = Series(self.values)._order(ascending).astype(int)
        return (self.take(ix), ix) if return_indexer else self.take(ix)

    def sortlevel(self, level=0, ascending=True):
        if self.nlevels == 1:
            return self.sort_values(True, ascending)
        first = level if isinstance(level, int) else self.names.index(level)
        order = [first] + [k for k in range(self.nlevels) if k != first]
        ix = np.array(
            sorted(
                range(len(self)),
                key=lambda i: tuple(self[i][j] for j in order),
                reverse=not ascending,
            ),
            int,
        )
        return self.take(ix), ix

    def map(self, mapper):
        return Index(Series(self.values).map(mapper).values, name=self.name)

    def memory_usage(self, deep=False):
        return Series(self.values).memory_usage(index=False, deep=deep)

    def infer_objects(self):
        return Index(self.tolist(), name=self.name)

    def format(self, name=False, formatter=str):
        return ([str(self.name or "")] if name else []) + [formatter(x) for x in self]

    def shift(self, periods=1, freq=None):
        if self.dtype.kind not in "mM":
            raise NotImplementedError("Expected date or duration labels")
        freq = freq or infer_freq(self)
        if not freq:
            raise ValueError("Missing frequency")
        step = to_timedelta(freq if freq[0].isdigit() else "1" + freq)
        return self._new(self.values + periods * step)

    @property
    def str(self):
        return Strings(self)

    def to_flat_index(self):
        return Index(self.values)

    def to_numpy(self, dtype=None, copy=False):
        return (
            np.array(self.values, dtype=dtype, copy=True)
            if copy
            else np.asarray(self.values, dtype=dtype)
        )

    def to_series(self, index=None, name=None):
        return Series(
            self.values,
            index=self if index is None else index,
            name=self.name if name is None else name,
        )

    def to_frame(self, index=True, name=None):
        names = self.names if name is None else _list(name)
        return DataFrame(
            {
                i if k is None else k: self.get_level_values(i).values
                for i, k in enumerate(names)
            },
            index=self if index else None,
        )

    def droplevel(self, level):
        if self.nlevels <= 1:
            raise ValueError("Cannot remove the only level")
        return Series(np.zeros(len(self)), index=self).droplevel(level).index


class RangeIndex(Index):
    def __init__(self, start=0, stop=None, step=1, name=None):
        if stop is None:
            start, stop = 0, start
        self.start, self.stop, self.step = start, stop, step
        self.name = name
        self.names = [name]

    @property
    def values(self):
        return np.arange(self.start, self.stop, self.step)

    def __len__(self):
        return len(range(self.start, self.stop, self.step))

    def __iter__(self):
        return iter(range(self.start, self.stop, self.step))

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return range(self.start, self.stop, self.step)[k]
        if isinstance(k, slice):
            r = range(self.start, self.stop, self.step)[k]
            return RangeIndex(r.start, r.stop, r.step, self.name)
        return (
            Index(
                self.start + np.asarray(k, dtype=np.int64) * self.step, name=self.name
            )
            if np.asarray(k).dtype.kind == "u"
            else super().__getitem__(k)
        )

    def get_loc(self, v):
        try:
            return range(self.start, self.stop, self.step).index(v)
        except ValueError:
            raise KeyError(v)


class MultiIndex(Index):
    @classmethod
    def from_tuples(cls, tuples, names=None):
        seq = list(tuples)
        obj = cls(_obj(seq))
        obj.names = (
            list(names) if names is not None else [None] * (len(seq[0]) if seq else 0)
        )
        if any(len(x) != len(obj.names) for x in seq):
            raise ValueError("Inconsistent level count")
        return obj

    @classmethod
    def from_arrays(cls, arrays, names=None):
        return cls.from_tuples(zip(*arrays, strict=True), names or [None] * len(arrays))

    @classmethod
    def from_product(cls, iterables, names=None):
        return cls.from_tuples(product(*iterables), names or [None] * len(iterables))

    def _new(self, v):
        return MultiIndex.from_tuples(v, self.names)

    @property
    def nlevels(self):
        return len(self.names)

    def get_level_values(self, level):
        j = level if isinstance(level, int) else self.names.index(level)
        return Index([x[j] for x in self], name=self.names[j])

    @classmethod
    def from_frame(cls, df, names=None):
        return cls.from_arrays(
            [s.values for _, s in df.items()], list(df) if names is None else names
        )

    @property
    def levels(self):
        if hasattr(self, "_levels"):
            return self._levels
        return [
            self.get_level_values(j).dropna().unique().sort_values()
            for j in range(self.nlevels)
        ]

    @property
    def codes(self):
        return [
            level.get_indexer(self.get_level_values(j))
            for j, level in enumerate(self.levels)
        ]

    @property
    def levshape(self):
        return tuple(map(len, self.levels))

    @property
    def dtypes(self):
        return Series([x.dtype for x in self.levels], index=self.names)

    def equal_levels(self, other):
        return self.nlevels == other.nlevels and all(
            a.equals(b) for a, b in zip(self.levels, other.levels)
        )

    def remove_unused_levels(self):
        return self._new(self.values)

    def reorder_levels(self, order):
        cols = [self.get_level_values(k) for k in order]
        return MultiIndex.from_arrays(cols, [c.name for c in cols])

    def swaplevel(self, i=-2, j=-1):
        order = list(range(self.nlevels))
        i = i if isinstance(i, int) else self.names.index(i)
        j = j if isinstance(j, int) else self.names.index(j)
        order[i], order[j] = order[j], order[i]
        return self.reorder_levels(order)

    def _recode(self, levels, codes):
        cols = []
        for lev, ix in zip(levels, codes, strict=True):
            ix = np.array(ix, dtype=np.int64)
            if np.any(ix < -1) or np.any(ix >= len(lev)):
                raise ValueError("Invalid code")
            cols.append(_take(lev.values, ix.astype(np.uint64)))
        result = MultiIndex.from_arrays(cols, self.names)
        result._levels = levels
        return result

    def set_codes(self, codes, level=None):
        if level is None:
            return self._recode(self.levels, codes)
        data = self.codes
        data[level if isinstance(level, int) else self.names.index(level)] = codes
        return self._recode(self.levels, data)

    def set_levels(self, levels, level=None):
        data = list(self.levels)
        if level is None:
            data = [Index(v) for v in levels]
        else:
            data[level if isinstance(level, int) else self.names.index(level)] = Index(
                levels
            )
        return self._recode(data, self.codes)

    def get_locs(self, seq):
        ok = np.ones(len(self), bool)
        for j, k in enumerate(seq):
            a = self.get_level_values(j)
            if isinstance(k, slice):
                if k.start is not None:
                    ok &= a.values >= k.start
                if k.stop is not None:
                    ok &= a.values <= k.stop
            else:
                ok &= a.isin(_list(k))
        hits = np.flatnonzero(ok)
        for j, k in reversed(list(enumerate(seq))):
            if isinstance(k, list):
                priority = {_key(v): i for i, v in enumerate(k)}
                level = self.get_level_values(j)
                hits = np.array(
                    sorted(hits, key=lambda i: priority[_key(level[i])]), int
                )
        return hits

    def get_loc_level(self, key, level=0, drop_level=True):
        a = self.get_level_values(level)
        mask = a.values == key
        if not mask.any():
            raise KeyError(key)
        subset = self[mask]
        return mask, subset.droplevel(level) if drop_level else subset

    def truncate(self, before=None, after=None):
        a = self.get_level_values(0)
        return self[
            np.array(
                [
                    (before is None or k >= before) and (after is None or k <= after)
                    for k in a
                ],
                bool,
            )
        ]


def _index(idx, n):
    if idx is None:
        return RangeIndex(n)
    if isinstance(idx, list) and idx and all(isinstance(a, list) for a in idx):
        idx = MultiIndex.from_arrays(idx)
    if len(idx) != n:
        raise ValueError("Length mismatch")
    return idx if isinstance(idx, Index) else Index(idx)


def _bool_indexer(idx, key):
    if isinstance(key,Series):
        if not idx.equals(key.index):
            positions=key.index.get_indexer(idx)
            if np.any(positions<0):
                raise IndexError("Unalignable boolean Series")
            a=key.values[positions]
        else:
            a=key.values
        if key._nullable is not None and key.dtype.kind=='b':
            a=np.fromiter((False if _na(x) else bool(x) for x in a),bool,len(a))
    else:
        a=np.asarray(key)
    if a.ndim!=1 or len(a)!=len(idx):
        raise IndexError("Wrong length for boolean mask")
    if a.dtype.kind!='b':
        raise ValueError("Expected boolean mask")
    return a


def _assign_column(s, rows, value):
    a=s.values.copy()
    if s._nullable is not None:
        a=a.astype(object)
    elif a.dtype.kind in "iub":
        vals=np.asarray(value)
        if vals.dtype.kind in 'fc' and (not np.isfinite(vals).all() or np.any(vals.real!=np.floor(vals.real))):
            a=a.astype(float)
        elif vals.dtype.kind in "OUS":
            a=a.astype(float if value is None else object)
        elif a.dtype.kind in 'iu':
            limits=np.iinfo(a.dtype)
            if np.any(vals<limits.min) or np.any(vals>limits.max):
                a=a.astype(object)
    a[rows]=value
    return Series(a,index=s.index,name=s.name,dtype=s._nullable)


class _Loc:
    def __init__(self,obj,label):
        self.obj,self.label=obj,label

    def _resolve(self,idx,k):
        if callable(k):
            k=k(self.obj)
        if isinstance(k,Series):
            if k.dtype.kind=='b':
                if not self.label:
                    raise ValueError("iloc requires an unindexed boolean mask")
                return _bool_indexer(idx,k)
            k=k.values
        if not self.label:
            if isinstance(k,(list,np.ndarray,Index)):
                if not len(k):return np.array([],int)
                a=np.asarray(k)
                if a.dtype.kind=='b':return _bool_indexer(idx,a)
                if a.dtype.kind not in 'iu':raise IndexError('Expected integer positions')
                return a
            if not isinstance(k,(slice,int,np.integer)):raise TypeError("Invalid positional key")
            return k
        if isinstance(k,slice):
            reverse=k.step is not None and k.step<0
            if k.step==0:raise ValueError("Zero slice step")
            if k.start is None and k.stop is None:return k
            def limit(v,side):
                if v is None:return None
                if isinstance(idx,RangeIndex) and idx.step==1:
                    return max(0,min(len(idx),int(v)-idx.start+int(side=='right')))
                return idx.get_slice_bound(v,side)
            if reverse:
                start=limit(k.start,'right')
                stop=limit(k.stop,'left')
                return slice(None if start is None else start-1 if start else -len(idx)-1,
                             None if not stop else stop-1,k.step)
            return slice(limit(k.start,'left'),limit(k.stop,'right'),k.step)
        if isinstance(k,(list,np.ndarray,Index)):
            if np.asarray(k).dtype.kind=='b':return _bool_indexer(idx,k)
            positions,missing=idx.get_indexer_non_unique(k)
            if len(missing):raise KeyError([k[i] for i in missing])
            return positions
        return idx.get_loc(k)

    def _axes(self,k):
        o=self.obj
        if isinstance(k,tuple) and self.label and isinstance(o.index,MultiIndex) and not isinstance(k[0],(slice,tuple,list)):
            try:return o.index.get_loc(k),slice(None)
            except KeyError:
                if len(k)!=2 or k[1] not in o:raise
        r,c=k if isinstance(k,tuple) else (k,slice(None))
        return self._resolve(o.index,r),self._resolve(o.columns,c)

    def __getitem__(self,k):
        o=self.obj
        if isinstance(o,Series):return o._slice(self._resolve(o.index,k))
        rows,cols=self._axes(k)
        if o._positional:
            ids = np.arange(len(o.columns))[cols]
            if np.isscalar(ids):
                return o._data[int(ids)]._slice(rows)
            sub = o._pick_columns(ids)
            return sub._row(rows) if isinstance(rows,(int,np.integer)) else sub._slice(rows)
        if isinstance(cols,(int,np.integer)):return o[o.columns[cols]]._slice(rows)
        sub=o[o.columns[cols].tolist()]
        return sub._row(rows) if isinstance(rows,(int,np.integer)) else sub._slice(rows)

    def __setitem__(self,k,value):
        o=self.obj
        if isinstance(o,Series):
            rows=self._resolve(o.index,k)
            if isinstance(value,Series):
                value=value.reindex(o.index[rows]).values if self.label else value.values
            o.values=_assign_column(o,rows,value).values
            return
        if self.label and isinstance(k,tuple) and len(k)==2 and isinstance(k[1],str) and k[1] not in o and not isinstance(o.index,MultiIndex):
            rows=self._resolve(o.index,k[0])
            if isinstance(rows,slice) and rows==slice(None):
                o[k[1]]=value
                return
            col=Series(np.full(len(o),np.nan),index=o.index,name=k[1])
            col.iloc[rows]=value
            o[k[1]]=col
            return
        rows,cols=self._axes(k)
        single=isinstance(rows,(int,np.integer))
        keys=[o.columns[cols]] if isinstance(cols,(int,np.integer)) else list(o.columns[cols])
        if isinstance(value,DataFrame):
            if self.label:value=value.reindex(o.index[rows],keys)
            value=value.values
        if isinstance(value,Series):
            if self.label:value=value.reindex(keys if single else o.index[rows])
            value=value.values
            if not single and len(keys)>1:value=np.repeat(value[:,None],len(keys),axis=1)
        shape=np.shape(value)
        if len(shape)>2 or (len(shape)==2 and shape[1]!=len(keys)):
            raise ValueError("Incompatible assignment shape")
        if len(shape)==1 and len(keys)>1 and shape[0]!=len(keys):
            raise ValueError("Incompatible assignment length")
        updates={}
        for i,key in enumerate(keys):
            v=np.asarray(value)[:,i] if len(shape)==2 else value[i] if len(shape)==1 and len(keys)>1 else value
            slot = int(np.atleast_1d(np.arange(len(o.columns))[cols])[i]) if o._positional else key
            updates[slot]=_assign_column(o._data[slot],rows,v)
        o._data.update(updates)

class Base:
    @property
    def sparse(self):
        return _Sparse(self)

    def to_xarray(self):
        import xarray as xr

        name = self.index.name or "index"
        coords = {name: self.index.values}
        if self.ndim == 1:
            return xr.DataArray(self.values, coords=coords, dims=[name], name=self.name)
        return xr.Dataset({k: (name, s.values) for k, s in self.items()}, coords=coords)

    def to_clipboard(self, excel=True, sep=None, **kwargs):
        _clipboard(
            self.to_csv(sep=sep or "\t", **kwargs)
            if excel
            else self.to_string(**kwargs)
        )

    def to_period(self, freq="D"):
        return self.set_axis(PeriodIndex(self.index.values, freq, name=self.index.name))

    def to_timestamp(self, how="start"):
        return self.set_axis(self.index.to_timestamp(how))

    def first(self, offset):
        return self._slice(
            self.index.values < self.index.values[0] + to_timedelta(offset)
        )

    def last(self, offset):
        return self._slice(
            self.index.values > self.index.values[-1] - to_timedelta(offset)
        )

    def bool(self):
        if self.size != 1 or not isinstance(self.values.flat[0], (bool, np.bool_)):
            raise ValueError("Expected one boolean")
        return bool(self.values.flat[0])

    def combine(self, other, func, fill_value=None):
        a, b = self.align(other)
        if self.ndim == 1:
            return Series(
                [
                    func(
                        u if k in self.index else fill_value,
                        v if k in other.index else fill_value,
                    )
                    for k, u, v in zip(a.index, a, b)
                ],
                index=a.index,
                name=self.name,
            )
        return DataFrame({c: func(a[c], b[c]) for c in a}, index=a.index)

    def compare(
        self, other, keep_shape=False, keep_equal=False, result_names=("self", "other")
    ):
        if (
            not self.index.equals(other.index)
            or self.ndim != other.ndim
            or self.ndim == 2
            and not self.columns.equals(other.columns)
        ):
            raise ValueError("Objects must be identically labeled")
        a = self.to_frame("_") if self.ndim == 1 else self
        b = other.to_frame("_") if self.ndim == 1 else other
        rows = np.zeros(len(a), bool)
        out = {}
        for k in a:
            diff = np.array([_key(u) != _key(v) for u, v in zip(a[k], b[k])], bool)
            rows |= diff
            if keep_shape or diff.any():
                for label, o in zip(result_names, [a, b]):
                    out[label if self.ndim == 1 else (k, label)] = (
                        o[k].values if keep_equal else o[k].where(diff).values
                    )
        cols = (
            Index(list(out))
            if self.ndim == 1
            else MultiIndex.from_tuples(out, [None, None])
        )
        if not keep_shape:
            out = {k: a[rows] for k, a in out.items()}
        return DataFrame(
            out, index=self.index if keep_shape else self.index[rows], columns=cols
        )

    def info(self, buf=None):
        import sys

        dest = sys.stdout if buf is None else buf
        print(type(self).__name__, self.shape, file=dest)
        for k, s in (self.items() if self.ndim == 2 else [(self.name, self)]):
            print(k, s.count(), "non-null", s.dtype, file=dest)

    def swapaxes(self, axis1, axis2):
        return self if axis1 == axis2 else self.T

    def convert_dtypes(self):
        if self.ndim == 1:
            return _convert(self)
        return DataFrame({k: _convert(s) for k, s in self.items()}, index=self.index)

    def _finish(self, result, inplace):
        if not inplace:
            return result
        self.__dict__.update(result.__dict__)
        return None

    def set_flags(self, allows_duplicate_labels=None):
        out = self.copy()
        flag = (
            self.flags.allows_duplicate_labels
            if allows_duplicate_labels is None
            else allows_duplicate_labels
        )
        if not flag and any(axis.has_duplicates for axis in self.axes):
            raise ValueError("Duplicate labels")
        out.flags = Flags(flag)
        return out

    def to_hdf(self, path_or_buf, key, mode="a"):
        with HDFStore(path_or_buf, mode) as store:
            store.put(key, self)

    def to_pickle(self, path):
        to_pickle(self, path)

    def to_latex(self, buf=None, index=True):
        tabulate = _format_rows

        df = self if self.ndim == 2 else self.to_frame()
        return _write(
            buf,
            tabulate(
                list(df.itertuples(index=index, name=None)),
                headers=([""] if index else []) + list(df),
                tablefmt="latex",
            ),
        )

    def plot(self, x=None, y=None, kind="line", ax=None, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        df = self.to_frame() if self.ndim == 1 else self
        axis = list(df.index) if x is None else df[x].values
        cols = (
            _list(y)
            if y is not None
            else [k for k in df if k != x and df[k].dtype.kind in "fiub"]
        )
        for k in cols:
            if kind == "hist":
                ax.hist(df[k].dropna().values, label=str(k), **kwargs)
            else:
                getattr(ax, {"line": "plot", "bar": "bar", "scatter": "scatter"}[kind])(
                    axis, df[k].values, label=str(k), **kwargs
                )
        if len(cols) > 1:
            ax.legend()
        return ax

    def hist(self, **kw):
        return self.plot(kind="hist", **kw)

    def tz_localize(self, tz):
        from zoneinfo import ZoneInfo

        zone = ZoneInfo(tz) if isinstance(tz, str) else tz

        def local(v):
            d = v.astype("datetime64[us]").item() if isinstance(v, np.datetime64) else v
            if d.tzinfo is not None and zone is not None:
                raise TypeError("Already timezone aware")
            return d.replace(tzinfo=zone)

        return self.set_axis(
            Index([local(v) for v in self.index], name=self.index.name)
        )

    def tz_convert(self, tz):
        from zoneinfo import ZoneInfo
        from datetime import timezone

        zone = ZoneInfo(tz) if isinstance(tz, str) else tz

        def convert(d):
            if not isinstance(d, datetime) or d.tzinfo is None:
                raise TypeError("Expected timezone-aware index")
            return (
                d.astimezone(zone)
                if zone is not None
                else d.astimezone(timezone.utc).replace(tzinfo=None)
            )

        return self.set_axis(
            Index([convert(v) for v in self.index], name=self.index.name)
        )

    def align(self, other, join="outer", axis=None, fill_value=None):
        def labels(a, b):
            if join == "left":
                return a
            if join == "right":
                return b
            if join == "inner":
                return [k for k in a if k in b]
            if join == "outer":
                return sorted(set(a) | set(b), key=_orderkey)
            raise ValueError(join)

        if self.ndim != other.ndim:
            raise ValueError("Expected objects with same dimensionality")
        rows = labels(self.index, other.index) if axis in (None, 0, "index") else None
        cols = (
            labels(self.columns, other.columns)
            if self.ndim == 2 and axis in (None, 1, "columns")
            else None
        )

        def reindex(o):
            result = o.reindex(rows) if o.ndim == 1 else o.reindex(rows, cols)
            return result if fill_value is None else result.fillna(fill_value)

        return reindex(self), reindex(other)

    def combine_first(self, other):
        a, b = self.align(other)
        if self.ndim == 1:
            return a.where(a.notna(), b.values)
        return DataFrame({k: a[k].combine_first(b[k]).values for k in a}, index=a.index)

    def update(self, other):
        if self.ndim == 1:
            rhs = other if isinstance(other, Series) else Series(other)
            rhs = rhs.reindex(self.index)
            ok = rhs.notna().values
            self.values[ok] = rhs.values[ok]
        else:
            for k in self:
                if k in other:
                    self[k].update(other[k])

    def transform(self, func):
        if isinstance(func, str):
            return getattr(self, func)()
        if self.ndim == 1:
            return func(self)
        return self._each(func)

    def dot(self, other):
        if isinstance(other, (DataFrame, Series)):
            labels = self.axes[-1]
            if set(labels) != set(other.index):
                raise ValueError("Incompatible labels")
            rhs = other.reindex(labels).values
        else:
            rhs = np.asarray(other)
        result = self.values @ rhs
        if result.ndim == 0:
            return result
        cols = other.columns if isinstance(other, DataFrame) else None
        if result.ndim == 1:
            return Series(result, index=self.index if self.ndim == 2 else cols)
        return DataFrame(result, index=self.index, columns=cols)

    __matmul__ = dot

    def rename_axis(self, mapper=..., axis=0, *, index=..., columns=..., copy=None, inplace=False):
        if self.ndim == 1 and columns is not ...:
            raise TypeError("unexpected keyword argument 'columns'")
        if mapper is not ...:
            if index is not ... or columns is not ...:
                raise TypeError("Cannot specify mapper with index or columns")
            if axis in (0, "rows", "index"):
                index = mapper
            elif self.ndim == 2 and axis in (1, "columns"):
                columns = mapper
            else:
                raise ValueError(f"No axis named {axis}")
        def rename(labels, arg):
            if arg is ...:
                return labels
            if callable(arg):
                arg = [arg(n) for n in labels.names]
            elif isinstance(arg, dict):
                arg = [arg.get(n, n) for n in labels.names]
            return labels.set_names(arg)
        rows = rename(self.index, index)
        cols = rename(self.columns, columns) if self.ndim == 2 else None
        result = self if inplace else self.copy(deep=copy is not False)
        result.index = rows
        if self.ndim == 2:
            result.columns = cols
            for _, col in result.items():
                col.index = rows
        if not inplace:
            return result

    def swaplevel(self, i=-2, j=-1):
        order = list(range(len(self.index.names)))
        order[i], order[j] = order[j], order[i]
        return self.reorder_levels(order)

    def reorder_levels(self, order):
        idx = self.index
        cols = [idx.get_level_values(level) for level in order]
        return self.set_axis(MultiIndex.from_arrays(cols, [x.name for x in cols]))

    def droplevel(self, level):
        idx = self.index
        drop = [
            i % len(idx.names) if isinstance(i, int) else idx.names.index(i)
            for i in _list(level)
        ]
        cols = [idx.get_level_values(i) for i in range(len(idx.names)) if i not in drop]
        if not cols:
            raise ValueError("Cannot drop every level")
        return self.set_axis(
            cols[0]
            if len(cols) == 1
            else MultiIndex.from_arrays(cols, [x.name for x in cols])
        )

    def xs(self, key, level=None, drop_level=True):
        if level is None and not isinstance(self.index, MultiIndex):
            return self.loc[key]
        level = 0 if level is None else level
        mask = self.index.get_level_values(level).values == key
        if not mask.any():
            raise KeyError(key)
        result = self._slice(mask)
        return result.droplevel(level) if drop_level else result

    def truncate(self, before=None, after=None, axis=None, copy=None):
        dim = 1 if axis in (1, "columns") else 0
        labels = self.axes[dim]
        if not (labels.is_monotonic_increasing or labels.is_monotonic_decreasing):
            raise ValueError("truncate requires a sorted index")
        def bound(v):
            if v is None:
                return None
            if isinstance(labels, PeriodIndex):
                return v if isinstance(v, Period) else Period(v, labels.freq)
            if labels.values.dtype.kind == "M":
                return to_datetime(v)
            if len(labels) and isinstance(labels[0], datetime):
                if isinstance(v, str):
                    v = Timestamp(v)
                if (v.tzinfo is None) != (labels[0].tzinfo is None):
                    raise TypeError("Cannot compare tz-naive and tz-aware datetime-like objects")
            return v
        before, after = bound(before), bound(after)
        if before is not None and after is not None and before > after:
            raise ValueError("Truncate: after must be after before")
        mask = np.array([(before is None or k >= before) and (after is None or k <= after) for k in labels], bool)
        return self[list(labels[mask])] if dim else self._slice(mask)

    def memory_usage(self, index=True, deep=False):
        import sys

        def count(a):
            return a.nbytes + (
                sum(sys.getsizeof(v) for v in a) if deep and a.dtype == object else 0
            )

        size = (
            (
                sys.getsizeof(range(len(self)))
                if isinstance(self.index, RangeIndex)
                else count(self.index.values)
            )
            if index
            else 0
        )
        if self.ndim == 1:
            return count(self.values) + size
        d = {"Index": size} if index else {}
        d.update({k: count(s.values) for k, s in self.items()})
        return Series(d)

    def infer_objects(self):
        def infer(s):
            return (
                Series(s.tolist(), index=s.index, name=s.name)
                if s.dtype == object
                else s.copy()
            )

        return infer(self) if self.ndim == 1 else self._each(infer)

    def resample(self, rule, on=None):
        idx = self.index.values if on is None else self[on].values
        return Resample(self if on is None else self.drop(columns=on), idx, rule)

    def asfreq(self, freq, fill_value=None):
        idx = date_range(self.index[0], self.index[-1], freq=freq)
        o = self.reindex(idx)
        return o if fill_value is None else o.fillna(fill_value)

    def asof(self, where):
        ix = np.searchsorted(self.index.values, where, side="right") - 1
        while ix >= 0:
            row = self.iloc[ix]
            if not _na(row) if self.ndim == 1 else not row.hasnans:
                return row
            ix -= 1
        return np.nan if self.ndim == 1 else Series(np.nan, index=self.columns)

    def at_time(self, time):
        t = datetime.strptime(time, "%H:%M").time() if isinstance(time, str) else time
        return self._slice(
            np.array(
                [v.astype("datetime64[us]").item().time() == t for v in self.index],
                bool,
            )
        )

    def between_time(self, start_time, end_time):
        a, b = [
            datetime.strptime(t, "%H:%M").time() if isinstance(t, str) else t
            for t in (start_time, end_time)
        ]
        times = [v.astype("datetime64[us]").item().time() for v in self.index]
        return self._slice(
            np.array([a <= v <= b if a <= b else v >= a or v <= b for v in times], bool)
        )

    def to_excel(self, excel_writer, sheet_name="Sheet1", index=True, header=True):
        import openpyxl

        df = self if self.ndim == 2 else self.to_frame()
        multi = isinstance(excel_writer, ExcelWriter)
        book = excel_writer.book if multi else openpyxl.Workbook()
        ws = book.create_sheet(sheet_name) if multi else book.active
        ws.title = sheet_name
        if header:
            ws.append(([self.index.name] if index else []) + df.columns.tolist())
        for row in df.itertuples(index=index, name=None):
            ws.append(
                [
                    None if _na(v) else v.item() if isinstance(v, np.generic) else v
                    for v in row
                ]
            )
        if not multi:
            book.save(excel_writer)
            book.close()

    def to_sql(self, name, con, if_exists="fail", index=True, index_label=None):
        df = self if self.ndim == 2 else self.to_frame()
        if index:
            df = df.rename_axis(index_label or df.index.name or "index").reset_index()
        fields = [_ident(k) for k in df]
        table = _ident(name)
        types = {"i": "INTEGER", "u": "INTEGER", "b": "INTEGER", "f": "REAL"}
        defs = ", ".join(
            _ident(k) + " " + types.get(s.dtype.kind, "TEXT") for k, s in df.items()
        )
        if if_exists not in ("fail", "replace", "append"):
            raise ValueError(if_exists)
        with con:
            if if_exists == "replace":
                con.execute("DROP TABLE IF EXISTS " + table)
            con.execute(
                "CREATE TABLE "
                + ("IF NOT EXISTS " if if_exists == "append" else "")
                + table
                + " ("
                + defs
                + ")"
            )

            def encode(v):
                if _na(v):
                    return None
                if isinstance(v, np.datetime64):
                    return str(v)
                return v.item() if isinstance(v, np.generic) else v

            con.executemany(
                "INSERT INTO "
                + table
                + " ("
                + ", ".join(fields)
                + ") VALUES ("
                + ", ".join(["?"] * len(fields))
                + ")",
                (tuple(map(encode, row)) for row in df.itertuples(False, None)),
            )
        return len(df)

    def to_markdown(self, buf=None, index=True, **kwargs):
        tabulate = _format_rows

        df = self if self.ndim == 2 else self.to_frame()
        return _write(
            buf,
            tabulate(
                list(df.itertuples(index=index, name=None)),
                headers=([""] if index else []) + list(df),
                tablefmt="pipe",
                **kwargs,
            ),
        )

    def to_string(self, buf=None, index=True, header=True):
        tabulate = _format_rows

        df = self if self.ndim == 2 else self.to_frame()
        rows = list(df.itertuples(index=index, name=None))
        fmt = get_option("display.float_format")
        if fmt:
            rows = [
                [fmt(v) if isinstance(v, (float, np.floating)) else v for v in row]
                for row in rows
            ]
        return _write(
            buf,
            tabulate(
                rows,
                headers=([""] if index else []) + list(df) if header else (),
                tablefmt="plain",
                floatfmt="." + str(get_option("display.precision")) + "g",
            ),
        )

    @property
    def axes(self):
        return [self.index] if self.ndim == 1 else [self.index, self.columns]

    def ewm(
        self,
        com=None,
        span=None,
        halflife=None,
        alpha=None,
        min_periods=0,
        adjust=True,
        ignore_na=False,
    ):
        if sum(x is not None for x in (com, span, halflife, alpha)) != 1:
            raise ValueError("Specify one decay parameter")
        if com is not None:
            alpha = 1 / (1 + com)
        if span is not None:
            alpha = 2 / (span + 1)
        if halflife is not None:
            alpha = 1 - 2 ** (-1 / halflife)
        if not 0 < alpha <= 1:
            raise ValueError("Invalid decay")
        return EWM(self, alpha, min_periods, adjust, ignore_na)

    def take(self, indices, axis=0):
        return self.iloc[:, indices] if axis else self.iloc[indices]

    def first_valid_index(self):
        mask = self.notna().values
        ix = np.flatnonzero(mask if self.ndim == 1 else mask.any(1))
        return self.index[ix[0]] if len(ix) else None

    def last_valid_index(self):
        mask = self.notna().values
        ix = np.flatnonzero(mask if self.ndim == 1 else mask.any(1))
        return self.index[ix[-1]] if len(ix) else None

    def reindex_like(self, other):
        return (
            self.reindex(other.index)
            if self.ndim == 1
            else self.reindex(other.index, other.columns)
        )

    def set_axis(self, labels, axis=0):
        if self.ndim == 1:
            return Series(self.values, index=labels, name=self.name)
        if axis in (1, "columns"):
            return DataFrame(
                dict(zip(labels, (s.values for _, s in self.items()), strict=True)),
                index=self.index,
            )
        return DataFrame({c: s.values for c, s in self.items()}, index=labels)

    def _affix(self, axis, prefix, suffix):
        if axis is None:
            axis = self.ndim - 1
        number = {"index": 0, "rows": 0, "columns": 1}.get(axis, axis)
        if number not in range(self.ndim):
            raise ValueError(f"No axis named {axis} for object type {type(self).__name__}")
        labels = self.axes[number]
        def affix(k):
            return f"{prefix}{k}{suffix}"
        if isinstance(labels, MultiIndex):
            result = MultiIndex.from_tuples([tuple(map(affix, k)) for k in labels], names=labels.names)
        else:
            result = Index([affix(k) for k in labels], name=labels.name)
        return self.set_axis(result, number)

    def add_prefix(self, prefix, axis=None):
        return self._affix(axis, prefix, "")

    def add_suffix(self, suffix, axis=None):
        return self._affix(axis, "", suffix)

    def filter(self, items=None, like=None, regex=None, axis=None):
        if axis is None:
            axis = self.ndim - 1
        labels = self.axes[axis]
        keep = (
            [x for x in items if x in labels]
            if items is not None
            else [
                x
                for x in labels
                if (like in str(x) if like is not None else re.search(regex, str(x)))
            ]
        )
        return self.loc[keep] if axis == 0 else self[keep]

    def squeeze(self, axis=None):
        if self.ndim == 1:
            return self.item() if len(self) == 1 else self
        if self.shape == (1, 1) and axis is None:
            return self.iloc[0, 0]
        if self.shape[1] == 1 and axis in (None, 1):
            return self.iloc[:, 0]
        if len(self) == 1 and axis in (None, 0):
            return self.iloc[0]
        return self

    @property
    def loc(self):
        return _Loc(self, True)

    @property
    def iloc(self):
        return _Loc(self, False)

    at = loc
    iat = iloc

    @property
    def empty(self):
        return 0 in self.shape

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def ndim(self):
        return len(self.shape)

    def head(self, n=5):
        return self._slice(slice(None, n))

    def tail(self, n=5):
        return self._slice(slice(-n if n else len(self), None))

    def to_numpy(self, dtype=None, copy=False):
        return (
            np.asarray(self.values, dtype=dtype).copy()
            if copy
            else np.asarray(self.values, dtype=dtype)
        )

    def __array__(self, dtype=None, copy=None):
        return self.to_numpy(dtype, copy)

    def equals(self, other):
        return (
            type(self) == type(other)
            and self.index.equals(other.index)
            and (self.ndim == 1 or self.columns.equals(other.columns))
            and self.shape == other.shape
            and all(
                _key(x) == _key(y) for x, y in zip(self.values.flat, other.values.flat)
            )
        )

    def rolling(self,window,min_periods=None,center=False,win_type=None,on=None,
                axis=0,closed=None,step=None,method="single"):
        if axis not in (0,"index") or win_type is not None or method!="single":
            raise NotImplementedError("Only unweighted column windows are supported")
        return Rolling(self,window,min_periods,center,step,closed,on)

    def expanding(self,min_periods=1):
        return Rolling(self,len(self),min_periods,expanding=True)

    def sample(self, n=None, frac=None, replace=False, random_state=None):
        if n is not None and frac is not None:
            raise ValueError("Specify n or frac")
        if frac is not None:
            n = round(len(self) * frac)
        return self._slice(
            np.random.RandomState(random_state).choice(
                len(self), 1 if n is None else n, replace=replace
            )
        )

    def sort_index(self, ascending=True):
        return self._slice(
            np.array(
                sorted(
                    range(len(self)),
                    key=lambda i: _orderkey(self.index[i]),
                    reverse=not ascending,
                ),
                dtype=int,
            )
        )

    def pipe(self, func, *args, **kwargs):
        return func(self, *args, **kwargs)

    def agg(self, func):
        if isinstance(func, str):
            return getattr(self, func)()
        if callable(func):
            return func(self)
        if isinstance(func, dict):
            return Series({k: self[k].agg(f) for k, f in func.items()})
        return (
            Series({f: self.agg(f) for f in func})
            if self.ndim == 1
            else DataFrame({c: self[c].agg(func) for c in self.columns})
        )

    aggregate = agg

    def to_json(self, path_or_buf=None, orient="columns"):
        if self.ndim == 1:
            data = self.to_dict() if orient != "values" else self.tolist()
        else:
            data = (
                self.to_dict({"columns": "dict"}.get(orient, orient))
                if orient != "values"
                else self.values.tolist()
            )

        def clean(v):
            if isinstance(v, dict):
                return {str(k): clean(i) for k, i in v.items()}
            if isinstance(v, list):
                return list(map(clean, v))
            if _na(v):
                return None
            if isinstance(v, np.generic):
                return v.item()
            return v

        return _write(
            path_or_buf, json.dumps(clean(data), separators=(",", ":"), default=str)
        )

    def to_csv(
        self,
        path_or_buf=None,
        sep=",",
        index=True,
        header=True,
        na_rep="",
        lineterminator="\n",
    ):
        df = self.to_frame() if self.ndim == 1 else self
        out = io.StringIO()
        writer = csv.writer(out, delimiter=sep, lineterminator=lineterminator)
        if header:
            writer.writerow((df.index.names if index else []) + df.columns.tolist())
        for i, row in zip(df.index, df.itertuples(index=False, name=None)):
            writer.writerow(
                (list(i) if isinstance(i, tuple) else [i] if index else [])
                + [na_rep if _na(v) else v for v in row]
                if index
                else [na_rep if _na(v) else v for v in row]
            )
        return _write(path_or_buf, out.getvalue())


class Series(Base):
    # A private, owned buffer can carry a known null count. Requesting a
    # mutable view permanently invalidates that metadata for this owner.
    @property
    def values(self):
        if self._shared:
            self._storage=self._storage.copy()
            self._shared=False
        self._null_count=None
        return self._storage

    @values.setter
    def values(self,array):
        self._storage=array
        self._shared=False
        self._null_count=None

    def __init__(self, data=None, index=None, dtype=None, name=None, copy=False):
        self.attrs = {}
        self.flags = Flags()
        if dtype is None and isinstance(data, Series):
            dtype = data._nullable
        self._nullable = (
            _nullable.get(dtype)
            if isinstance(dtype, str)
            else dtype if isinstance(dtype, _NullableDtype) else None
        )
        self._cat = data if isinstance(data, Categorical) else None
        if isinstance(dtype, CategoricalDtype):
            self._cat = Categorical(data, dtype.categories, dtype.ordered)
            dtype = None
        if dtype == "category":
            self._cat = Categorical(data)
        if self._cat is not None:
            data = self._cat.values
        if isinstance(data, dict):
            if index is None:
                index = list(data)
            data = [data.get(k, np.nan) for k in index]
        if isinstance(data, Series):
            if name is None:
                name = data.name
            if index is None:
                index = data.index
            elif not data.index.equals(index):
                data = data.reindex(index)
            data = data.values
        if data is None:
            data = [] if index is None else [np.nan] * len(index)
        if np.isscalar(data):
            data = [data] * (1 if index is None else len(index))
        self.values = (
            _cast_nullable(data, self._nullable)
            if self._nullable is not None
            else _array(data, dtype)
        )
        if copy:
            self.values = self.values.copy()
        self.index = _index(index, len(self.values))
        self.name = name

    @property
    def shape(self):
        return self._storage.shape

    @property
    def dtype(self):
        return self._nullable or self._storage.dtype

    @property
    def str(self):
        return Strings(self)

    @property
    def dt(self):
        return Dates(self)

    @property
    def hasnans(self):
        if self._null_count is not None and not get_option("mode.use_inf_as_na"):
            return bool(self._null_count)
        return bool(_mask(self._storage).any())

    def __len__(self):
        return len(self._storage)

    def __iter__(self):
        return iter(self.values)

    def __repr__(self):
        return repr(self.to_dict())

    def __bool__(self):
        raise ValueError("Ambiguous truth value")

    def __getitem__(self, k):
        if isinstance(k, slice):
            return self._slice(k)
        return self.loc[k]

    def __setitem__(self, k, v):
        if isinstance(k,slice):
            self.iloc[k]=v
        else:
            self.loc[k]=v

    def _new(self, v):
        if (type(v) is np.ndarray and v.ndim == 1 and len(v) == len(self.index)
                and v.dtype.kind in "biufcMm" and v.flags.c_contiguous and v.flags.aligned):
            result = Series.__new__(Series)
            result.values, result.index, result.name = v, self.index, self.name
            result.attrs, result.flags = {}, Flags()
            result._cat = result._nullable = None
            return result
        return Series(v, index=self.index, name=self.name)

    def _slice(self, k):
        if isinstance(k, (int, np.integer)):
            return _box(self.values[k])
        return Series(self.values[k], index=self.index[k], name=self.name,dtype=self._nullable)

    def _take(self, ix):
        return Series(_take(self.values, ix), index=self.index[ix], name=self.name,dtype=self._nullable)

    def copy(self, deep=True):
        return Series(self, index=self.index, copy=deep)

    def rename(self, name):
        return Series(self.values, index=self.index, name=name)

    def reindex(self, index):
        if self.index.equals(index):
            return Series(self.values, index=index, name=self.name,dtype=self._nullable)
        ix = self.index.get_indexer(index)
        values=self.values.astype(object) if self._nullable is not None else self.values
        return Series(_take(values,ix.astype(np.uint64)),index=index,name=self.name,dtype=self._nullable)

    def to_frame(self, name=None):
        k = self.name if name is None else name
        return DataFrame({0 if k is None else k: self.values}, index=self.index)

    def tolist(self):
        return self.values.tolist()

    to_list = tolist

    def to_dict(self, *, into=dict):
        from collections import defaultdict
        from collections.abc import Mapping
        cls = into if isinstance(into, type) else type(into)
        if not issubclass(cls, Mapping):
            raise TypeError(f"unsupported type: {cls}")
        pairs = ((k, _box(v)) for k, v in self.items())
        if issubclass(cls, defaultdict):
            if isinstance(into, type):
                raise TypeError("to_dict() only accepts initialized defaultdicts")
            return cls(into.default_factory, pairs)
        return cls(pairs)

    def items(self):
        return zip(self.index, self)

    def item(self):
        if len(self) != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        return _box(self.values[0])

    def astype(self, dtype):
        if (
            isinstance(dtype, (_NullableDtype, CategoricalDtype))
            or isinstance(dtype, str)
            and (dtype in _nullable or dtype == "category")
        ):
            return Series(self.values, index=self.index, name=self.name, dtype=dtype)
        return self._new(self.values.astype(dtype))

    def _float(self):
        v = self.values
        if v.dtype == np.float64 and v.flags.c_contiguous and v.flags.aligned:
            return v
        return np.require(v, dtype="float64", requirements=["C", "A"])

    def _agg(self, op, skipna=True, ddof=1):
        if not skipna and self.hasnans:
            return np.nan
        if op == 1 and (self.dtype.kind != "f" or get_option("mode.use_inf_as_na")):
            return int((~_mask(self.values)).sum())
        if self.dtype.kind in "OmM" or self.dtype.kind in "iub" and op in (0, 3, 4):
            a = self.values[~_mask(self.values)]
            if op == 0:
                return a.sum() if len(a) else 0
            if op in (3, 4):
                if self.dtype.kind in "Mm":
                    return _box(a.min() if op == 3 else a.max()) if len(a) else NaT
                return (a.min() if op == 3 else a.max()) if len(a) else np.nan
        if op >= 5 and ddof != 1:
            a = self._float()
            a = a[~np.isnan(a)]
            if len(a) <= ddof:
                return np.nan
            return a.var(ddof=ddof) if op == 5 else a.std(ddof=ddof)
        v = _call("reduce", self._float(), op)
        return int(v) if op == 1 else v

    def sum(self, skipna=True, min_count=0):
        if (_native is not None and skipna and not min_count and self._nullable is None
                and type(self._storage) is np.ndarray and self._storage.dtype == np.float64 and self._storage.flags.c_contiguous and self._storage.flags.aligned):
            return _native.reduce(self._storage,0,_workers)
        return (
            np.nan if min_count and self.count() < min_count else self._agg(0, skipna)
        )

    def count(self):
        return self._agg(1)

    def mean(self, skipna=True):
        if (_native is not None and skipna and self._nullable is None
                and type(self._storage) is np.ndarray and self._storage.dtype == np.float64 and self._storage.flags.c_contiguous and self._storage.flags.aligned):
            return _native.reduce(self._storage,2,_workers)
        return self._agg(2, skipna)

    def min(self, skipna=True):
        return self._agg(3, skipna)

    def max(self, skipna=True):
        return self._agg(4, skipna)

    def var(self, skipna=True, ddof=1):
        return self._agg(5, skipna, ddof)

    def std(self, skipna=True, ddof=1):
        if (_native is not None and skipna and ddof==1 and self._nullable is None
                and type(self._storage) is np.ndarray and self._storage.dtype == np.float64 and self._storage.flags.c_contiguous and self._storage.flags.aligned):
            return _native.reduce(self._storage,6,_workers)
        return self._agg(6, skipna, ddof)

    def median(self, skipna=True):
        return self.quantile(0.5) if skipna or not self.hasnans else np.nan

    def quantile(self, q=0.5, interpolation="linear"):
        a = self.values[~_mask(self.values)]
        v = (
            np.quantile(a, q, method=interpolation)
            if len(a)
            else np.full(np.shape(q), np.nan)
        )
        return float(v) if np.isscalar(q) else Series(v, index=q, name=self.name)

    def prod(self):
        return self.dropna().values.prod()

    product = prod

    def any(self,skipna=True):
        if not skipna and self._nullable is not None and self.hasnans:
            return True if self.dropna().values.any() else NA
        return bool((self.dropna() if skipna else self).values.any())

    def all(self,skipna=True):
        if not skipna and self._nullable is not None and self.hasnans:
            return NA if self.dropna().values.all() else False
        return bool((self.dropna() if skipna else self).values.all())

    def idxmin(self):
        return self.index[np.nanargmin(self.values)]

    def idxmax(self):
        return self.index[np.nanargmax(self.values)]

    def describe(self):
        return Series(
            [
                self.count(),
                self.mean(),
                self.std(),
                self.min(),
                *self.quantile([0.25, 0.5, 0.75]),
                self.max(),
            ],
            index=["count", "mean", "std", "min", "25%", "50%", "75%", "max"],
            name=self.name,
        )

    def _map(self, op, a=0):
        if _native is not None and op<=4 and len(self)>=262144:
            return self._new(_native.apply(self._float(),float(a),op,min(_workers,5) if len(self.values)<2097152 else _workers))
        out = np.empty(len(self))
        if _workers > 1 and op <= 4 and len(self) >= 2097152:
            _parallel("map", (self._float(),out), op, float(a))
        else:
            _call("map", self._float(), out, op, float(a))
        return self._new(out)

    def _bin(self, b, op):
        x = self.values
        if isinstance(b, Series):
            if not self.index.equals(b.index):
                if op in ("eq", "ne", "lt", "gt", "ge", "le"):
                    raise ValueError("Different labels")
                ix,l,r=self.index.join(b.index,how='outer',return_indexers=True)
                first=Series(_take(x,l.astype(np.uint64)),index=ix,name=self.name)
                second=Series(_take(b.values,r.astype(np.uint64)),index=ix,name=b.name)
                return first._bin(second,op)
            b = b.values
        if self._nullable is not None:
            rhs=np.asarray(b) if isinstance(b,np.ndarray) else np.asarray(b,dtype=object)
            if rhs.ndim==0:rhs=np.full(len(self),b,dtype=object)
            if rhs.shape!=x.shape:raise ValueError("Length mismatch")
            if self.dtype.kind=="b" and op in ("and_","or_","xor"):
                def encode(values):
                    return np.fromiter((2 if _na(v) else int(bool(v)) for v in values),np.uint8,len(values))
                codes=np.empty(len(self),np.uint8)
                _call("logic",encode(x),encode(rhs),codes,("and_","or_","xor").index(op))
                out=np.array([False,True,None],dtype=object)[codes]
                return Series(out,index=self.index,name=self.name,dtype="boolean")
            ok=~(_mask(x)|_mask(rhs))
            out=np.full(len(x),None,object)
            left=x[ok].astype(self.dtype.numpy_dtype)
            right=np.asarray(rhs[ok].tolist())
            if not len(right):right=left.copy()
            with np.errstate(divide="ignore",invalid="ignore"):
                values=getattr(operator,op)(left,right)
            out[ok]=values
            if op in ("lt","le","gt","ge","eq","ne"):dtype="boolean"
            elif values.dtype.kind=="f":dtype="Float64"
            else:dtype=self._nullable
            return Series(out,index=self.index,name=self.name,dtype=dtype)
        if x.dtype == np.float64 and op in ("add", "sub", "mul", "truediv"):
            code = ("add", "sub", "mul", "truediv").index(op)
            if np.isscalar(b) and isinstance(b, (float, int, np.number)):
                return self._map(code, b)
            if (
                isinstance(b, np.ndarray)
                and b.dtype == np.float64
                and b.shape == x.shape
            ):
                right = np.require(b, requirements=["C", "A"])
                if _native is not None and len(x)>=262144:
                    return self._new(_native.apply(self._float(),right,code,min(_workers,4) if len(x)<2097152 else _workers))
                y = np.empty(len(self))
                if _workers > 1 and len(x) >= 786432:
                    _parallel("binary", (x,right,y), code)
                else:
                    _call("binary", x, right, y, code)
                return self._new(y)
        return self._new(getattr(operator, op)(x, b))

    def __invert__(self):
        if self._nullable is not None and self.dtype.kind=="b":
            return self._bin(True,"xor")
        return self._new(~self.values)

    def __neg__(self):
        return self._new(-self.values)

    def abs(self):
        return self._new(abs(self.values))

    __abs__ = abs

    def round(self, decimals=0, *args, **kwargs):
        if kwargs.pop("out", None) is not None or args:
            raise ValueError("the 'out' parameter is not supported")
        if kwargs:
            raise TypeError("Unexpected rounding argument")
        if self.values.dtype.kind in "bO" or self._nullable is not None:
            result = self.copy()
            if self._nullable and self.dtype.kind in "fiu":
                result.values[:] = [v if _na(v) else round(v, decimals) for v in self]
            return result
        return self._new(self.values.round(decimals))

    __round__ = round

    def clip(self, lower=None, upper=None, *, axis=None, inplace=False, out=None):
        if out is not None:
            raise ValueError("the 'out' parameter is not supported")
        def prepare(v):
            if self.values.dtype.kind == "M" and isinstance(v, datetime):
                return np.datetime64(v, np.datetime_data(self.values.dtype)[0])
            if isinstance(v, Series):
                v = (v if v.index.equals(self.index) else v.reindex(self.index)).values
            if isinstance(v, (list, tuple, np.ndarray, Index)):
                if len(v) != len(self):
                    raise ValueError("Length mismatch")
                return v
            return None if _na(v) else v
        lo, hi = prepare(lower), prepare(upper)
        vector = (list, tuple, np.ndarray, Index)
        if not isinstance(lo, vector) and not isinstance(hi, vector):
            if lo is not None and hi is not None and lo > hi:
                lo, hi = hi, lo
            if self.values.dtype.kind in "iuf" and (lo is not None or hi is not None):
                return self._finish(Series(np.clip(self.values, lo, hi), index=self.index, name=self.name, dtype=self._nullable), inplace)
        def pick(v, i):
            return v[i] if isinstance(v, vector) else v
        result = []
        for i, x in enumerate(self):
            a, b = pick(lo,i), pick(hi,i)
            if not _na(x):
                if not _na(a) and x < a:
                    x = a
                if not _na(b) and x > b:
                    x = b
            result.append(x)
        if self.values.dtype.kind in "iu" and any(isinstance(v, vector) and any(map(_na,v)) and not all(map(_na,v)) for v in (lo,hi)):
            import warnings
            warnings.warn("Downcasting behavior in Series and DataFrame methods 'where' is deprecated", FutureWarning, stacklevel=2)
        dtype = self._nullable or (self.values.dtype if self.values.dtype.kind in "OmM" else None)
        return self._finish(Series(result,index=self.index,name=self.name,dtype=dtype),inplace)

    def between(self, left, right, inclusive="both"):
        if inclusive not in ("both", "left", "right", "neither"):
            raise ValueError("Inclusive has to be either string of 'both','left', 'right', or 'neither'.")
        if self.values.dtype.kind == "O" and self.hasnans:
            valid = ~_mask(self.values)
            out = np.zeros(len(self), bool)
            def subset(x):
                return np.asarray(x)[valid] if isinstance(x, (Series, Index, list, np.ndarray)) else x
            out[valid] = self[valid].between(subset(left), subset(right), inclusive).values
            return self._new(out)
        lower = self >= left if inclusive in ("both", "left") else self > left
        upper = self <= right if inclusive in ("both", "right") else self < right
        return lower & upper

    def isin(self, values):
        return self._new(np.isin(self.values, list(values)))

    def where(self, cond, other=np.nan):
        return self._new(np.where(cond, self.values, other))

    def mask(self, cond, other=np.nan):
        return self.where(~np.asarray(cond), other)

    def isna(self):
        return self._new(_mask(self.values))

    isnull = isna

    def notna(self):
        return ~self.isna()

    notnull = notna

    def dropna(self):
        return self._slice(~_mask(self.values))

    def fillna(self, value=None, method=None, inplace=False, limit=None):
        if method is not None:
            if value is not None:
                raise ValueError("Choose value or method")
            out = {
                "ffill": self.ffill,
                "bfill": self.bfill,
                "pad": self.ffill,
                "backfill": self.bfill,
            }[method](limit)
        else:
            if value is None:
                raise ValueError("Specify value")
            out = self._fill_value(value)
            if limit is not None:
                if limit < 1:
                    raise ValueError("Invalid limit")
                mask = np.cumsum(_mask(self.values)) > limit
                out.values[mask] = self.values[mask]
        return self._finish(out, inplace)

    def _fill_value(self, value):
        if self._nullable is not None:
            v=self.values.astype(object)
            v[_mask(v)]=value
            return Series(v,index=self.index,name=self.name,dtype=self._nullable)
        if self.dtype == np.float64 and isinstance(value, (int, float, np.number)):
            if self._null_count==0 and not get_option("mode.use_inf_as_na"):
                float(value)  # validate scalar even when there is nothing to fill
                out=self._new(self._storage)
                out._null_count=0
                out._shared=self._shared=True
                return out
            return self._map(4, value)
        if not self.hasnans:
            return self.copy()
        a = self.values.copy()
        try:
            a[_mask(a)] = value
        except (ValueError, TypeError):
            a = a.astype(object)
            a[_mask(a)] = value
        return self._new(a)

    def _fill(self, rev, limit):
        if limit is None:
            limit = len(self)
        elif limit < 1:
            raise ValueError("limit must be positive")
        if self.dtype == np.float64:
            a = np.empty(len(self))
            _call("fill", self.values, a, rev, limit)
        else:
            a = self.values.copy()
            last = None
            for i in (reversed(range(len(self))) if rev else range(len(self))):
                if not _na(a[i]):
                    last = i
                elif last is not None and abs(i - last) <= limit:
                    a[i] = a[last]
        return self._new(a)

    def ffill(self, limit=None):
        return self._fill(0, limit)

    def bfill(self, limit=None):
        return self._fill(1, limit)

    def interpolate(self):
        a = self._float().copy()
        ix = np.flatnonzero(~np.isnan(a))
        if len(ix):
            a[ix[0] :] = np.interp(np.arange(ix[0], len(a)), ix, a[ix])
        return self._new(a)

    def _cumulative(self,op,skipna):
        if self._nullable is not None:
            valid=~_mask(self.values)
            x=np.full(len(self),0 if op==5 else 1,dtype=self.dtype.numpy_dtype)
            x[valid]=self.values[valid]
            y=(x.cumsum() if op==5 else x.cumprod()).astype(object)
            y[~valid if skipna else np.maximum.accumulate(~valid)]=None
            dtype="Int64" if self.dtype.kind in "ib" else "UInt64" if self.dtype.kind=="u" else self.dtype
            return Series(y,index=self.index,name=self.name,dtype=dtype)
        if self.values.dtype.kind=='f' and skipna:
            return self._map(op)
        return self._new(self.values.cumsum() if op==5 else self.values.cumprod())

    def cumsum(self,skipna=True):
        return self._cumulative(5,skipna)

    def cumprod(self,skipna=True):
        return self._cumulative(6,skipna)

    def shift(self, periods=1, fill_value=None):
        if self._nullable is not None:
            a=np.roll(self.values.astype(object),periods)
            if periods>0:a[:periods]=fill_value
            elif periods<0:a[periods:]=fill_value
            return Series(a,index=self.index,name=self.name,dtype=self._nullable)
        if periods == 1 and self.dtype == np.float64 and fill_value is None:
            return self._map(8)
        ix = np.arange(len(self)) - periods
        if fill_value is None:
            return self._new(_take(self.values, ix.astype(np.uint64)))
        a = np.roll(self.values, periods)
        a[(ix < 0) | (ix >= len(self))] = fill_value
        return self._new(a)

    def diff(self, periods=1):
        p = int(periods)
        if p != periods:
            raise ValueError("periods must be an integer")
        a = self.values
        if p == 1 and a.dtype == np.float64:
            return self._map(7)
        if a.dtype.kind in "iub" or (a.dtype.kind == "O" and any(isinstance(v,datetime) for v in a)):
            end = max(0,len(a)-abs(p))
            x, y = a[max(p,0):][:end], a[max(-p,0):][:end]
            if a.dtype.kind == "O":
                from datetime import timezone
                def us(t):
                    if _na(t):
                        return np.datetime64("NaT","us")
                    if t.tzinfo is not None:
                        t = t.astimezone(timezone.utc).replace(tzinfo=None)
                    return np.datetime64(t,"us")
                out = np.full(len(a), np.timedelta64("NaT"), dtype="timedelta64[ns]")
                if end:
                    out[max(p,0):max(p,0)+end] = np.array(list(map(us,x))) - np.array(list(map(us,y)))
            else:
                boolean = a.dtype.kind == "b"
                dtype = object if boolean else np.float32 if a.dtype.kind == "i" and a.itemsize <= 2 else float
                out = np.full(len(a), np.nan, dtype=dtype)
                out[max(p,0):max(p,0)+end] = x ^ y if boolean else x-y
            return self._new(out)
        return self - self.shift(p)

    def pct_change(self, periods=1):
        return self / self.shift(periods) - 1

    def _order(self, ascending=True):
        if self.dtype == np.float64:
            ix = np.empty(len(self), np.uint64)
            if _workers > 1 and 262144 <= len(self) <= 0xffffffff:
                _parallel_order(self.values, ix, int(not ascending))
            elif len(self) >= 1024:
                _call(
                    "radix",
                    self.values,
                    ix,
                    np.empty_like(ix),
                    np.empty_like(ix),
                    np.empty(2048, np.uint64),
                    int(not ascending),
                )
            else:
                _call("sort", self.values, ix, np.empty_like(ix), int(not ascending))
            return ix
        ok = ~_mask(self.values)
        return np.array(
            sorted(
                np.flatnonzero(ok), key=self.values.__getitem__, reverse=not ascending
            )
            + list(np.flatnonzero(~ok)),
            np.uint64,
        )

    def sort_values(
        self,
        ascending=True,
        kind="stable",
        na_position="last",
        ignore_index=False,
        inplace=False,
        key=None,
    ):
        target = key(self) if key else self
        ix = target._order(ascending)
        if na_position == "first":
            na = _mask(target.values)[ix]
            ix = np.concatenate([ix[na], ix[~na]])
        elif na_position != "last":
            raise ValueError(na_position)
        result = self._take(ix)
        if ignore_index:
            result = result.reset_index(drop=True)
        return self._finish(result, inplace)

    def nlargest(self, n=5):
        return self.sort_values(False).head(n)

    def nsmallest(self, n=5):
        return self.sort_values().head(n)

    def duplicated(self, keep="first"):
        if self.values.dtype.kind == "O" and self._nullable is None:
            marker = object()
            return self._new(_duplicates([marker if v is None else v for v in self], keep))
        return self._new(_duplicates(self, keep))

    def drop_duplicates(self, keep="first", inplace=False, ignore_index=False):
        result = self._slice(~self.duplicated(keep).values)
        if ignore_index:
            result = result.reset_index(drop=True)
        return self._finish(result, inplace)

    def unique(self):
        return self.drop_duplicates().values

    def nunique(self, dropna=True):
        return len((self.dropna() if dropna else self).unique())

    def value_counts(self, normalize=False, sort=True, ascending=False, dropna=True):
        counts = Counter(_key(v) for v in self if not dropna or not _na(v))
        keys = list(counts)
        if sort:
            ix = np.argsort(
                np.asarray(list(counts.values()), np.int64), kind="quicksort"
            )
            if not ascending:
                ix = (
                    len(keys)
                    - 1
                    - np.argsort(
                        np.asarray(list(counts.values())[::-1], np.int64),
                        kind="quicksort",
                    )
                )[::-1]
            keys = [keys[i] for i in ix]
        a = np.array([counts[k] for k in keys], np.int64)
        return Series(
            a / a.sum() if normalize else a,
            index=Index([np.nan if k is _NULL else k for k in keys], name=self.name),
            name="proportion" if normalize else "count",
        )

    def map(self, mapper):
        return self._new(
            [mapper(x) if callable(mapper) else mapper.get(x, np.nan) for x in self]
        )

    apply = map

    def replace(self, to_replace, value=None):
        d = to_replace if isinstance(to_replace, dict) else {to_replace: value}
        return self.map(lambda x: d.get(x, x))

    def groupby(self, by, **kwargs):
        return DataFrame({"_k": by, "_v": self.values}, index=self.index).groupby(
            "_k", **kwargs
        )["_v"]

    def reset_index(self, drop=False):
        return (
            Series(self.values, name=self.name)
            if drop
            else self.to_frame().reset_index()
        )

    @property
    def list(self):
        return _ListAccessor(self)

    @property
    def struct(self):
        return _StructAccessor(self)

    @property
    def cat(self):
        if self._cat is None:
            raise AttributeError("Not categorical")
        return self._cat

    @property
    def is_unique(self):
        return not self.duplicated().values.any()

    @property
    def is_monotonic_increasing(self):
        return not self.hasnans and bool(np.all(self.values[1:] >= self.values[:-1]))

    @property
    def is_monotonic_decreasing(self):
        return not self.hasnans and bool(np.all(self.values[1:] <= self.values[:-1]))

    @property
    def dtypes(self):
        return self.dtype

    @property
    def nbytes(self):
        return self.values.nbytes

    @property
    def array(self):
        return self.values

    @property
    def T(self):
        return self

    def transpose(self):
        return self

    def keys(self):
        return self.index

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def argmax(self):
        return int(np.nanargmax(self.values))

    def argmin(self):
        return int(np.nanargmin(self.values))

    def argsort(self):
        return self._new(self._order().astype(int))

    def searchsorted(self, value, side="left", sorter=None):
        if isinstance(value, DataFrame):
            raise ValueError("Value must be 1-D array-like or scalar, DataFrame is not supported")
        if self.values.dtype.kind == "M":
            value = np.asarray(value, dtype=self.values.dtype)
        return self.values.searchsorted(value, side=side, sorter=sorter)

    def repeat(self, repeats, axis=None):
        if axis is not None:
            raise ValueError("the 'axis' parameter is not supported")
        return self._slice(np.arange(len(self)).repeat(repeats))

    def ravel(self, order="C"):
        return self.values.ravel(order)

    def mode(self, dropna=True):
        counts = self.value_counts(dropna=dropna)
        if not len(counts):
            return Series([], name=self.name, dtype=self.dtype)
        return Series(
            sorted(counts.index[counts.values == counts.max()], key=_orderkey),
            name=self.name,
        )

    def rank(self, method="average", ascending=True, pct=False):
        if self.dtype.kind in "iuMmO":
            ok=~_mask(self.values)
            x=np.full(len(self),np.nan)
            if ok.any():x[ok]=np.unique(self.values[ok],return_inverse=True)[1]
        else:x = self._float()
        y = np.empty(len(self))
        code = ["average", "min", "max", "first", "dense"].index(method)
        if (_workers > 1 and 262144 <= len(x) <= 0x7fffffff
                and code != 4 and not pct):
            _parallel_order(x, y, int(not ascending), code)
        else:
            _call("rank", x, Series(x)._order(ascending), y, code, int(pct))
        return self._new(y)

    def _corr(self, other, min_periods, cov, ddof):
        if not self.index.equals(other.index):
            other = other.reindex(self.index)
        if len(self)>=8192 and (ddof is None or ddof>=0):
            x,y=self._float(),other._float()
            def block(bounds):
                lo,hi=bounds
                stats=np.empty(6)
                _call("fast_corr",x[lo:hi],y[lo:hi],stats)
                return stats
            parts=_partitions(len(x)) if len(x)>=262144 else [(0,len(x))]
            count=mx=my=sx=sy=cross=0.
            for n,u,v,xx,yy,xy in _run_jobs(block,parts):
                if not n:
                    continue
                total=count+n
                dx,dy=u-mx,v-my
                weight=(count*n)/total
                sx+=xx+weight*dx*dx
                sy+=yy+weight*dy*dy
                cross+=xy+weight*dx*dy
                mx+=dx*(n/total)
                my+=dy*(n/total)
                count=total
            if count < (1 if min_periods is None else min_periods):
                return np.nan
            if cov:
                denom=count-(1 if ddof is None else ddof)
                return cross/denom if denom>0 else np.nan
            if sx<=0 or sy<=0:
                return np.nan
            return float(np.clip(cross/np.sqrt(sx)/np.sqrt(sy),-1.,1.))
        return _call(
            "corr",
            self._float(),
            other._float(),
            1 if min_periods is None else min_periods,
            cov,
            1 if ddof is None else ddof,
        )

    def corr(self, other, method="pearson", min_periods=None):
        if method == "spearman":
            b = other.reindex(self.index)
            ok = self.notna() & b.notna()
            return self[ok].rank().corr(b[ok].rank(), min_periods=min_periods)
        if method == "kendall" or callable(method):
            b = other.reindex(self.index)
            ok = self.notna().values & b.notna().values
            if ok.sum() < (min_periods or 1):
                return np.nan
            if callable(method):
                return method(self.values[ok], b.values[ok])
            from scipy.stats import kendalltau

            return float(kendalltau(self.values[ok], b.values[ok])[0])
        if method != "pearson":
            raise ValueError(
                "method must be either 'pearson', 'spearman', 'kendall', or a callable, "
                + str(method)
            )
        return self._corr(other, min_periods, 0, 1)

    def cov(self, other, min_periods=None, ddof=1):
        return self._corr(other, min_periods, 1, ddof)

    def skew(self):
        return _call("moment", self._float(), 3)

    def kurt(self):
        return _call("moment", self._float(), 4)

    kurtosis = kurt

    def view(self, dtype=None):
        return self._new(self.values.view(self.dtype if dtype is None else dtype))

    def pop(self, item):
        v = self[item]
        remaining = self.drop(item)
        self.index, self.values = remaining.index, remaining.values
        return v

    def case_when(self, caselist):
        if not isinstance(caselist, list):
            raise TypeError(f"The caselist argument should be a list; instead got {type(caselist)}")
        if not caselist:
            raise ValueError("provide at least one boolean condition, with a corresponding replacement.")
        def resolve(v):
            v = v(self) if callable(v) else v
            if isinstance(v, Series):
                return (v if v.index.equals(self.index) else v.reindex(self.index)).values
            return v
        resolved = []
        nullable = self._nullable
        for i, pair in enumerate(caselist):
            if len(pair) != 2:
                raise ValueError(f"Argument {i} must have length 2; a condition and replacement; instead got length {len(pair)}.")
            if isinstance(pair[1], Series) and pair[1]._nullable:
                nullable = "Float64" if self.dtype.kind == "f" else pair[1]._nullable
            resolved.append(tuple(map(resolve, pair)))
        out = self.values.copy()
        for i in reversed(range(len(resolved))):
            cond, value = resolved[i]
            try:
                mask = np.asarray(cond)
                if mask.shape != out.shape or mask.dtype.kind != "b":
                    raise ValueError("Expected boolean condition")
                out = np.where(mask, value, out)
                if out.shape != self.values.shape:
                    raise ValueError("Shape mismatch")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Failed to apply condition{i} and replacement{i}.") from exc
        return Series(out, index=self.index, name=self.name, dtype=nullable)

    def divmod(self, other):
        return self // other, self % other

    def rdivmod(self, other):
        return other // self, other % self

    __divmod__ = divmod
    __rdivmod__ = rdivmod

    def autocorr(self, lag=1):
        return self.corr(self.shift(lag))

    def sem(self, ddof=1):
        n = self.count()
        return self.std(ddof=ddof) / np.sqrt(n) if n > ddof else np.nan

    def _scan(self, high):
        y = np.empty(len(self))
        _call("scan", self._float(), y, high)
        return self._new(y)

    def cummax(self):
        return self._scan(1)

    def cummin(self):
        return self._scan(0)

    def factorize(self, sort=False):
        return factorize(self, sort)

    def drop(self, labels=None, index=None):
        keys = set(_list(labels if index is None else index))
        return self._slice(np.array([k not in keys for k in self.index], bool))

    def unstack(self, level=-1, fill_value=None):
        if len(self.index.names) != 2:
            raise ValueError("Expected two levels")
        df = DataFrame(
            {
                "row": self.index.get_level_values(0).values,
                "col": self.index.get_level_values(1).values,
                "val": self.values,
            }
        )
        out = (
            df.pivot(columns="col", index="row", values="val")
            if level in (-1, 1, self.index.names[1])
            else df.pivot(columns="row", index="col", values="val")
        )
        return out if fill_value is None else out.fillna(fill_value)

    def explode(self, ignore_index=False):
        vals = []
        labels = []
        for k, v in self.items():
            items = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
            vals.extend(items or [np.nan])
            labels.extend([k] * max(1, len(items)))
        return Series(vals, index=None if ignore_index else labels, name=self.name)


def _attach_ops(cls):
    for name in [
        "add",
        "sub",
        "mul",
        "truediv",
        "floordiv",
        "mod",
        "pow",
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "and_",
        "or_",
        "xor",
    ]:

        def f(self, other, op=name):
            return self._bin(other, op)

        setattr(cls, "__" + name.rstrip("_") + "__", f)
        setattr(cls, name, f)
    cls.div = cls.divide = cls.truediv
    cls.multiply = cls.mul
    cls.subtract = cls.sub
    for name in ["add", "sub", "mul", "truediv", "mod", "pow", "floordiv"]:

        def r(self, v, op=name):
            return (
                self._new(getattr(operator, op)(v, self.values))
                if self.ndim == 1
                else self._each(lambda s: getattr(s, "r" + op)(v))
            )

        setattr(cls, "r" + name, r)
        setattr(cls, "__r" + name + "__", r)
    cls.rdiv = cls.rtruediv


_attach_ops(Series)


class DataFrame(Base):
    _positional = False

    @classmethod
    def _from_parts(cls, parts, index, columns):
        labels = columns if isinstance(columns, Index) else Index(columns)
        parts = list(parts)
        if len(parts) != len(labels):
            raise ValueError("Wrong number of columns")
        if len(set(labels)) == len(labels):
            return cls(dict(zip(labels, parts)), index=index, columns=labels)
        out = cls(dict(enumerate(parts)), index=index)
        out.columns = labels
        out._positional = True
        for label, series in out.items():
            series.name = label
        return out

    def _pick_columns(self, positions):
        ids = np.asarray(positions, dtype=np.intp)
        parts = list(self._data.values())
        return DataFrame._from_parts([parts[i] for i in ids], self.index, self.columns[ids])

    def round(self, decimals=0, *args, **kwargs):
        from collections.abc import Mapping
        if args or kwargs.pop("out", None) is not None:
            raise ValueError("the 'out' parameter is not supported")
        if kwargs:
            raise TypeError("Unexpected rounding argument")
        if isinstance(decimals, Series):
            if not decimals.index.is_unique:
                raise ValueError("Index of decimals must be unique")
            decimals = decimals.to_dict()
        if isinstance(decimals, Mapping):
            if not all(isinstance(d,(int,np.integer)) for d in decimals.values()):
                raise TypeError("Values in decimals must be integers")
        elif not isinstance(decimals, (int,np.integer)):
            raise TypeError("decimals must be an integer, a dict-like or a Series")
        def rounded(k, s):
            d = decimals.get(k) if isinstance(decimals, Mapping) else decimals
            return s.round(d) if d is not None and s.dtype.kind in "iufc" else s.copy()
        return DataFrame._from_parts([rounded(k,v) for k,v in self.items()], self.index, self.columns)

    __round__ = round

    def __init__(self, data=None, index=None, columns=None, dtype=None, copy=None):
        # Like pandas, own arrays supplied in a dict unless explicitly borrowed.
        own_arrays=isinstance(data,dict) and copy is not False
        self.attrs = {}
        self.flags = Flags()
        if data is None:
            data = {}
        if isinstance(data, DataFrame) and data._positional and columns is None:
            result = DataFrame._from_parts([Series(v, dtype=dtype, copy=copy) for _,v in data.items()],
                                           data.index if index is None else index, data.columns)
            self.__dict__.update(result.__dict__)
            return
        if columns is not None and len(set(columns)) != len(columns):
            if isinstance(data, dict):
                unique = DataFrame(data,index=index,columns=list(dict.fromkeys(columns)),dtype=dtype,copy=copy)
                result = DataFrame._from_parts([unique[k] for k in columns],unique.index,columns)
            else:
                temp = DataFrame(data,index=index,columns=range(len(columns)),dtype=dtype,copy=copy)
                result = DataFrame._from_parts(temp._data.values(),temp.index,columns)
            self.__dict__.update(result.__dict__)
            return
        if isinstance(data, DataFrame):
            if index is None:
                index = data.index
            data = data._data
        if isinstance(data, Series):
            if index is None:
                index = data.index
            data = {0 if data.name is None else data.name: data}
        if not isinstance(data, dict):
            rows = list(data)
            if rows and isinstance(rows[0], dict):
                if columns is None:
                    columns = list(dict.fromkeys(k for row in rows for k in row))
                data = {k: [row.get(k, np.nan) for row in rows] for k in columns}
            else:
                if rows and isinstance(rows[0], Series):
                    rows = [list(row) for row in rows]
                if rows and np.isscalar(rows[0]):
                    rows = [[v] for v in rows]
                if columns is None:
                    columns = range(
                        len(rows[0])
                        if rows
                        else (
                            data.shape[1]
                            if isinstance(data, np.ndarray) and data.ndim == 2
                            else 0
                        )
                    )
                if any(len(row) != len(columns) for row in rows):
                    raise ValueError("Wrong number of columns")
                data = {k: [row[i] for row in rows] for i, k in enumerate(columns)}
            if index is None:
                index = RangeIndex(len(rows))
        if columns is None:
            columns = list(data)
        self.columns = columns if isinstance(columns, Index) else Index(columns)
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate column labels unsupported")
        series = [v for v in data.values() if isinstance(v, Series)]
        if index is None and series:
            index = series[0].index
            if any(not v.index.equals(index) for v in series[1:]):
                index = sorted(set().union(*(v.index for v in series)), key=_orderkey)
        if index is None:
            lengths = [
                len(x) for x in data.values() if not np.isscalar(x) and x is not None
            ]
            if data and not lengths:
                raise ValueError("Scalar input needs index")
            index = RangeIndex(lengths[0] if lengths else 0)
        self.index = _index(index, len(index))
        self._data = {
            k: Series(
                data.get(k, np.nan), index=self.index, dtype=dtype, name=k,
                copy=copy or (own_arrays and isinstance(data.get(k),np.ndarray))
            )
            for k in columns
        }
        if own_arrays:
            for k,col in self._data.items():
                if (type(data.get(k)) is np.ndarray and col._nullable is None and
                        col.dtype==np.float64 and col._storage.flags.owndata):
                    col._null_count=int(np.count_nonzero(np.isnan(col._storage)))

    @classmethod
    def from_records(cls, data, **kw):
        return cls(data, **kw)

    @classmethod
    def from_dict(cls, data, orient="columns", **kw):
        if orient == "index":
            return cls(list(data.values()), index=list(data), **kw)
        return cls(data, **kw)

    def __iter__(self):
        return iter(self.columns)

    def __len__(self):
        return len(self.index)

    def __contains__(self, k):
        return k in self.columns if self._positional else k in self._data

    def __repr__(self):
        return repr(self.to_dict("list"))

    def __getattr__(self, k):
        if k in self.__dict__.get("_data", {}):
            return self[k]
        raise AttributeError(k)

    def items(self):
        return zip(self.columns, self._data.values()) if self._positional else self._data.items()

    def keys(self):
        return self.columns

    def get(self, k, default=None):
        return self[k] if k in self else default

    @property
    def shape(self):
        return (len(self), len(self.columns))

    @property
    def values(self):
        if not self._data:
            return np.empty(self.shape)
        parts = [s.values for s in self._data.values()]
        kinds = {a.dtype.kind for a in parts}
        if len(kinds) > 1 and kinds - set("fiuc"):
            a = np.empty(self.shape, object)
            for i, v in enumerate(parts):
                a[:, i] = list(v)
            return a
        return np.column_stack(parts)

    @property
    def dtypes(self):
        return Series([s.dtype for s in self._data.values()], index=self.columns)

    @property
    def T(self):
        return DataFrame(self.values.T, index=self.columns, columns=self.index)

    def transpose(self):
        return self.T

    def _row(self, i):
        return Series(
            [s.values[i] for _,s in self.items()], index=self.columns, name=self.index[i]
        )

    def iterrows(self):
        for i, k in enumerate(self.index):
            yield k, self._row(i)

    def itertuples(self, index=True, name="Pandas"):
        from collections import namedtuple

        fields = (["Index"] if index else []) + list(self)
        cls = namedtuple(name, fields, rename=True) if name else None
        for row in zip(*(([self.index] if index else []) + list(self._data.values()))):
            yield cls(*row) if cls else row

    def to_dict(self, orient="dict"):
        if orient == "list":
            return {k: s.tolist() for k, s in self.items()}
        if orient == "series":
            return dict(self.items())
        if orient == "dict":
            return {k: s.to_dict() for k, s in self.items()}
        if orient == "records":
            return [dict(zip(self, row)) for row in self.itertuples(False, None)]
        if orient == "index":
            return dict(zip(self.index, self.to_dict("records")))
        if orient == "split":
            return dict(
                index=self.index.tolist(),
                columns=self.columns.tolist(),
                data=self.values.tolist(),
            )
        raise ValueError(orient)

    def __getitem__(self, k):
        if type(k) is str and not self._positional:
            return self._data[k]
        if isinstance(k, Series):
            k = _bool_indexer(self.index,k) if k.dtype.kind=="b" else k.values
        if isinstance(k, slice):
            return self._slice(k)
        if isinstance(k, (list, np.ndarray, Index)):
            if np.asarray(k).dtype.kind == "b":
                mask = np.ascontiguousarray(k).view(np.uint8)
                if mask.ndim != 1 or len(mask) != len(self):
                    raise ValueError("Wrong length for boolean mask")
                if (len(mask) >= 65536 and (_workers > 1 or len(self.columns)>=3) and not self._positional and
                        isinstance(self.index, RangeIndex) and self.index.start==0 and
                        self.index.step==1 and all(v.dtype==np.float64 and v._nullable is None
                            for v in self._data.values())):
                    return self._mask_parallel(mask)
                # This private buffer doubles as the result index for default labels.
                ix = np.empty(np.count_nonzero(mask), np.uint64)
                count = _call("nonzero", mask, ix)
                return self._take(ix[:count], owned=True)
            if self._positional or len(set(k)) != len(k):
                positions = []
                for key in k:
                    matches = [i for i,c in enumerate(self.columns) if _key(c)==_key(key)]
                    if not matches:
                        raise KeyError(key)
                    positions.extend(matches)
                return self._pick_columns(positions)
            return DataFrame({c: self[c].values for c in k}, index=self.index)
        if self._positional:
            ids = [i for i,c in enumerate(self.columns) if _key(c)==_key(k)]
            if not ids:
                raise KeyError(k)
            return self._data[ids[0]] if len(ids)==1 else self._pick_columns(ids)
        return self._data[k]

    def __setitem__(self, k, v):
        if self._positional:
            ids = [i for i,c in enumerate(self.columns) if _key(c)==_key(k)]
            if ids:
                self.isetitem(ids,v)
            else:
                col = Series(v,index=self.index,name=k)
                self._data[len(self.columns)] = col
                self.columns = Index([*self.columns,k])
            return
        self._data[k] = Series(v, index=self.index, name=k)
        self.columns = Index(list(self._data))

    def __delitem__(self, k):
        if self._positional:
            if k not in self:
                raise KeyError(k)
            result = self._pick_columns([i for i,c in enumerate(self.columns) if _key(k)!=_key(c)])
            self._positional = result._positional
            self.__dict__.update(result.__dict__)
            return
        del self._data[k]
        self.columns = Index(list(self._data))

    def pop(self, k):
        s = self[k]
        del self[k]
        return s

    def _slice(self, k):
        if self._positional:
            return DataFrame._from_parts([s._slice(k) for _,s in self.items()],self.index[k],self.columns)
        return DataFrame({c: s.values[k] for c, s in self.items()}, index=self.index[k])

    def _mask_parallel(self, mask):
        if _native is not None and len(self.columns)>=3:
            cols=list(self.items())
            n=len(mask)
            width=min(_workers,6) if n < 2097152 else _workers
            counts=tuple(int(np.count_nonzero(mask[i*n//width:(i+1)*n//width])) for i in range(width))
            x,y,z,positions=_native.pack(mask,*(s.values for k,s in cols[:3]),width,counts)
            data={k:v for (k,_),v in zip(cols,(x,y,z))}
            for k,series in cols[3:]:
                data[k]=np.empty(len(positions))
                _gather_into((series.values,),positions,(data[k],))
            return DataFrame(data,index=Index(positions.view(np.int64),name=self.index.name),copy=False)
        jobs=[]
        size=0
        for lo,hi in _partitions(len(mask),131072):
            end=size+np.count_nonzero(mask[lo:hi])
            if end>size:
                jobs.append((lo,hi,size,end))
            size=end
        positions=np.empty(size,np.uint64)
        data={k:np.empty(size) for k in self.columns}
        cols=[(s.values,data[k]) for k,s in self.items()]
        def gather(job):
            lo,hi,start,end=job
            ix=positions[start:end]
            rest=cols
            if len(cols)>=3:
                (a,x),(b,y),(c,z)=cols[:3]
                count=_call("compact_three",mask[lo:hi],ix,a[lo:hi],b[lo:hi],c[lo:hi],
                            x[start:end],y[start:end],z[start:end],lo)
                rest=cols[3:]
            else:
                count=_call("mask_indices",mask[lo:hi],ix,lo)
            if count!=end-start:
                raise ValueError("Mask changed during filtering")
            for i in range(0,len(rest)-1,2):
                (a,x),(b,y)=rest[i:i+2]
                _call("take_pair",a,b,ix,x[start:end],y[start:end])
            if len(rest)%2:
                a,x=rest[-1]
                _call("take",a,ix,x[start:end])
        _run_jobs(gather,jobs)
        return DataFrame(data,index=Index(positions.view(np.int64),name=self.index.name),copy=False)

    def _take(self, ix, *, owned=False):
        if self._positional:
            return self._slice(ix)
        if (owned and isinstance(self.index, RangeIndex) and
                self.index.start == 0 and self.index.step == 1 and ix.dtype == np.uint64):
            labels = Index(ix.view(np.int64), name=self.index.name)
        else:
            labels = self.index[ix]
        if owned and len(ix) >= 1024 and len(self.columns) >= 2:
            data = {}
            pending = None
            for key, series in self.items():
                values = series.values
                if values.dtype != np.float64 or series._nullable is not None:
                    data[key] = series._take(ix)
                    continue
                out = np.empty(len(ix))
                data[key] = out
                if pending is None:
                    pending = (values, out)
                else:
                    _gather_into((pending[0],values),ix,(pending[1],out))
                    pending = None
            if pending is not None:
                _gather_into((pending[0],),ix,(pending[1],))
            return DataFrame(data, index=labels,copy=False)
        return DataFrame(
            {c: _take(s.values, ix) if s._nullable is None else s._take(ix)
             for c, s in self.items()}, index=labels
        )

    def copy(self, deep=True):
        return DataFrame._from_parts([s.copy(deep=deep) for _,s in self.items()],self.index,self.columns.copy())

    def assign(self, **kwargs):
        out = self.copy()
        for k, v in kwargs.items():
            out[k] = v(out) if callable(v) else v
        return out

    def _each(self, f):
        if self._positional:
            return DataFrame._from_parts([f(s) for _,s in self.items()], self.index, self.columns)
        return DataFrame({k: f(s).values for k, s in self.items()}, index=self.index)

    def _bin(self, b, op):
        if isinstance(b, Series):
            labels=self.columns if self.columns.equals(b.index) else self.columns.union(b.index)
            left=self.reindex(columns=labels)
            rhs=b.reindex(labels)
            return DataFrame({c:left[c]._bin(rhs.values[i],op) for i,c in enumerate(labels)},index=self.index)
        if isinstance(b, DataFrame):
            if not self.columns.equals(b.columns) or not self.index.equals(b.index):
                if op in ("eq","ne","lt","gt","le","ge"):
                    raise ValueError("Different labels")
                left,right=self.align(b)
                return left._bin(right,op)
            return DataFrame(
                {k: self[k]._bin(b[k], op).values for k in self}, index=self.index
            )
        return self._each(lambda s: s._bin(b, op))

    def astype(self, dtype):
        return self._each(
            lambda s: s.astype(
                dtype.get(s.name, s.dtype) if isinstance(dtype, dict) else dtype
            )
        )

    def apply(self, func, axis=0):
        if axis in (1, "columns"):
            return Series([func(s) for _, s in self.iterrows()], index=self.index)
        out = {k: func(s) for k, s in self.items()}
        return (
            DataFrame(out)
            if any(isinstance(v, Series) for v in out.values())
            else Series(out)
        )

    def map(self, func):
        return self._each(lambda s: s.map(func))

    def describe(self):
        return DataFrame(
            {c: self[c].describe() for c in self if self[c].dtype.kind in "iuf"}
        )

    def isna(self):
        return self._each(lambda s: s.isna())

    isnull = isna

    def notna(self):
        return self._each(lambda s: s.notna())

    notnull = notna

    def fillna(self, value=None, method=None, inplace=False, limit=None):
        if isinstance(value, dict):
            out = self._each(
                lambda s: s.fillna(value[s.name], limit=limit) if s.name in value else s
            )
        else:
            out = self._each(lambda s: s.fillna(value, method=method, limit=limit))
        return self._finish(out, inplace)

    def dropna(self, axis=0, how="any", subset=None, thresh=None):
        target = self if subset is None else self[_list(subset)]
        mask = target.notna().values
        n = mask.sum(axis=0 if axis in (1, "columns") else 1)
        minimum = (
            thresh
            if thresh is not None
            else (1 if how == "all" else mask.shape[0 if axis in (1, "columns") else 1])
        )
        return (
            self[self.columns[n >= minimum]]
            if axis in (1, "columns")
            else self._slice(n >= minimum)
        )

    def drop(
        self,
        labels=None,
        axis=0,
        index=None,
        columns=None,
        errors="raise",
        inplace=False,
    ):
        if labels is not None:
            if axis in (1, "columns"):
                columns = labels
            else:
                index = labels
        out = self
        if columns is not None:
            keys = set(_list(columns))
            if errors == "raise" and keys - set(self):
                raise KeyError(keys - set(self))
            out = self[[c for c in self if c not in keys]]
        if index is not None:
            keys = set(_list(index))
            if errors == "raise" and keys - set(self.index):
                raise KeyError(keys - set(self.index))
            out = out._slice(np.array([k not in keys for k in self.index], bool))
        return self._finish(out, inplace)

    def rename(
        self,
        mapper=None,
        index=None,
        columns=None,
        axis=0,
        inplace=False,
        errors="ignore",
        copy=False,
    ):
        if mapper is not None:
            if axis in (1, "columns"):
                columns = mapper
            else:
                index = mapper

        def rename_one(f, k):
            return f(k) if callable(f) else f.get(k, k) if f is not None else k

        if errors == "raise":
            for mapper, axis in [(columns, self.columns), (index, self.index)]:
                if isinstance(mapper, dict) and set(mapper) - set(axis):
                    raise KeyError(set(mapper) - set(axis))
        out = DataFrame(
            {rename_one(columns, k): v.values for k, v in self.items()},
            index=(
                self.index
                if index is None
                else [rename_one(index, i) for i in self.index]
            ),
            copy=copy,
        )
        return self._finish(out, inplace)

    def reindex(self, index=None, columns=None):
        idx = self.index if index is None else index
        return DataFrame(
            {
                c: (
                    self[c].reindex(idx).values
                    if c in self
                    else np.full(len(idx), np.nan)
                )
                for c in (self.columns if columns is None else columns)
            },
            index=idx,
        )

    def set_index(
        self, keys, drop=True, append=False, inplace=False, verify_integrity=False
    ):
        keys = _list(keys)
        arrays = (
            [self.index.get_level_values(j).values for j in range(self.index.nlevels)]
            if append
            else []
        )
        names = list(self.index.names) if append else []
        for key in keys:
            if isinstance(key, (Index, Series, np.ndarray)):
                arrays.append(np.asarray(key))
                names.append(getattr(key, "name", None))
            else:
                arrays.append(self[key].values)
                names.append(key)
        ix = (
            Index(arrays[0], name=names[0])
            if len(arrays) == 1
            else MultiIndex.from_arrays(arrays, names)
        )
        if verify_integrity and ix.has_duplicates:
            raise ValueError("Duplicate index")
        remove = {k for k in keys if not isinstance(k, (Index, Series, np.ndarray))}
        return self._finish(
            DataFrame(
                {k: v.values for k, v in self.items() if not drop or k not in remove},
                index=ix,
            ),
            inplace,
        )

    def reset_index(self, drop=False):
        data = {}
        if not drop:
            for j, name in enumerate(self.index.names):
                k = (
                    name
                    if name is not None
                    else (
                        "index"
                        if len(self.index.names) == 1 and "index" not in self
                        else f"level_{j}"
                    )
                )
                if k in self:
                    raise ValueError("Index label conflicts with column")
                data[k] = self.index.get_level_values(j).values
        data.update({k: v.values for k, v in self.items()})
        return DataFrame(data, index=RangeIndex(len(self)))

    def filter_rows(self, col, op, value):
        if self[col].dtype == np.float64 and op in (">", "<", "=="):
            if len(self)>=262144 and _workers>1:
                return self[{">":operator.gt,"<":operator.lt,"==":operator.eq}[op](self[col].values,float(value))]
            ix = np.empty(len(self), np.uint64)
            n = _call(
                "select",
                self[col].values,
                ix,
                {">": 0, "<": 1, "==": 2}[op],
                float(value),
            )
            ix.resize(n, refcheck=False)
            return self._take(ix, owned=True)
        return self[
            getattr(
                operator,
                {">": "gt", "<": "lt", "==": "eq", ">=": "ge", "<=": "le", "!=": "ne"}[
                    op
                ],
            )(self[col], value)
        ]

    def sort_values(
        self,
        by,
        ascending=True,
        ignore_index=False,
        kind="stable",
        na_position="last",
        key=None,
        inplace=False,
    ):
        cols = _list(by)
        asc = ascending if isinstance(ascending, list) else [ascending] * len(cols)
        out = self
        for c, d in reversed(list(zip(cols, asc, strict=True))):
            target = key(out[c]) if key else out[c]
            ix = target._order(d)
            if na_position == "first":
                missing = _mask(target.values)[ix]
                ix = np.concatenate([ix[missing], ix[~missing]])
            elif na_position != "last":
                raise ValueError(na_position)
            out = out._take(ix, owned=True)
        return self._finish(
            out.reset_index(drop=True) if ignore_index else out, inplace
        )

    def nlargest(self, n, columns):
        return self.sort_values(columns, False).head(n)

    def nsmallest(self, n, columns):
        return self.sort_values(columns).head(n)

    def _keys(self, cols):
        return (
            self[cols[0]].values
            if len(cols) == 1
            else list(zip(*(self[k] for k in cols)))
        )

    def duplicated(self, subset=None, keep="first"):
        return Series(
            _duplicates(
                self._keys(list(self) if subset is None else _list(subset)), keep
            ),
            index=self.index,
        )

    def drop_duplicates(
        self, subset=None, keep="first", ignore_index=False, inplace=False
    ):
        out = self[~self.duplicated(subset, keep)]
        return self._finish(
            out.reset_index(drop=True) if ignore_index else out, inplace
        )

    def groupby(self, by=None, as_index=True, sort=True, dropna=True, level=None):
        if level is not None:
            keys = [self.index.get_level_values(x) for x in _list(level)]
            data = {
                k.name if k.name is not None else f"level_{i}": k.values
                for i, k in enumerate(keys)
            }
            return self.assign(**data).groupby(list(data), as_index, sort, dropna)
        if isinstance(by, Grouper):
            if by.freq:
                return self.resample(by.freq, on=by.key)
            if by.level is not None:
                key = self.index.get_level_values(by.level)
                return self.assign(_level=key.values).groupby(
                    "_level", as_index, sort, dropna
                )
            by = by.key
        return GroupBy(self, _list(by), as_index, sort, dropna)

    def merge(
        self,
        right,
        how="inner",
        on=None,
        left_on=None,
        right_on=None,
        left_index=False,
        right_index=False,
        sort=False,
        suffixes=("_x", "_y"),
        copy=None,
        indicator=False,
        validate=None,
    ):
        if left_index and right_index:
            return self.join(
                right, how=how, lsuffix=suffixes[0], rsuffix=suffixes[1], sort=sort
            )
        if left_index or right_index:
            temp = "__rf_join_index__"
            while temp in self or temp in right:
                temp += "_"
            left = self.assign(**{temp: self.index.values}) if left_index else self
            other = right.assign(**{temp: right.index.values}) if right_index else right
            ix = temp + "_pos"
            if left_index:
                other = other.assign(**{ix: right.index.values})
            else:
                left = left.assign(**{ix: self.index.values})
            out = merge(
                left,
                other,
                how,
                on,
                temp if left_index else left_on,
                temp if right_index else right_on,
                suffixes,
                sort,
                indicator,
                validate,
            )
            return out.drop(columns=temp).set_index(ix).rename_axis(None)
        out = merge(
            self, right, how, on, left_on, right_on, suffixes, sort, indicator, validate
        )
        return out.copy() if copy else out

    def melt(self, **kwargs):
        return melt(self, **kwargs)

    def pivot(self, *, columns, index=None, values=None):
        return pivot(self, columns, index, values)

    def pivot_table(self, **kwargs):
        return pivot_table(self, **kwargs)

    def eval(self, expr):
        assignment = re.fullmatch(r"([a-zA-Z_]\w*)\s*=(?!=)\s*(.+)", expr.strip())
        if assignment:
            return self.assign(
                **{assignment[1]: _expression(assignment[2], self._data)}
            )
        return _expression(expr, self._data)

    def query(self, expr):
        mask = _expression(expr, self._data)
        if not isinstance(mask, Series) or mask.dtype.kind != "b":
            raise ValueError("Expected boolean expression")
        return self[mask]

    def boxplot(self, column=None, ax=None, **kw):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        cols = (
            list(self.select_dtypes(include="number"))
            if column is None
            else _list(column)
        )
        ax.boxplot([self[k].dropna().values for k in cols], tick_labels=cols, **kw)
        return ax

    def unstack(self, level=-1, fill_value=None):
        d = {}
        for c in self:
            wide = self[c].unstack(level, fill_value)
            for k, s in wide.items():
                d[(c, k)] = s
        return DataFrame(d, columns=MultiIndex.from_tuples(d))

    def to_xml(self, path_or_buffer=None, index=True, root_name="data", row_name="row"):
        import xml.etree.ElementTree as ET

        root = ET.Element(root_name)
        df = self.reset_index() if index else self
        for row in df.to_dict("records"):
            elem = ET.SubElement(root, row_name)
            for k, v in row.items():
                if not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9.-]*", str(k)):
                    raise ValueError(k)
                ET.SubElement(elem, str(k)).text = None if _na(v) else str(v)
        return _write(path_or_buffer, ET.tostring(root, encoding="unicode"))

    def corrwith(self, other):
        return Series(
            {
                k: s.corr(other[k] if isinstance(other, DataFrame) else other)
                for k, s in self.items()
            }
        )

    def isetitem(self, loc, value):
        positions = np.atleast_1d(np.arange(len(self.columns))[loc])
        if isinstance(value, DataFrame):
            vals = [v for _, v in value.items()]
        elif isinstance(value, np.ndarray) and value.ndim == 2:
            vals = list(value.T)
        else:
            vals = [value] * len(positions)
        if len(positions) != len(vals):
            raise ValueError(f"Got {len(positions)} positions but value has {len(vals)} columns")
        replacements = {}
        for pos, v in zip(positions, vals):
            key = self.columns[pos]
            replacements[pos if self._positional else key] = Series(v, index=self.index, name=key, copy=True)
        self._data.update(replacements)

    def value_counts(
        self, subset=None, normalize=False, sort=True, ascending=False, dropna=True
    ):
        counts = self.groupby(
            list(self) if subset is None else subset, dropna=dropna
        ).size()
        if sort:
            counts = counts.sort_values(ascending=ascending)
        return (
            (counts / counts.sum()).rename("proportion")
            if normalize
            else counts.rename("count")
        )

    def mode(self):
        return DataFrame({k: s.mode() for k, s in self.items()})

    @property
    def style(self):
        return _Style(self)

    def to_gbq(
        self, destination_table, project_id=None, if_exists="fail", *, client=None
    ):
        from google.cloud import bigquery

        if client is None:
            client = bigquery.Client(project=project_id)
        config = bigquery.LoadJobConfig()
        config.autodetect = True
        config.write_disposition = {
            "fail": "WRITE_EMPTY",
            "append": "WRITE_APPEND",
            "replace": "WRITE_TRUNCATE",
        }[if_exists]
        return client.load_table_from_json(
            json.loads(self.to_json(orient="records")),
            destination_table,
            job_config=config,
        ).result()

    def to_stata(self, path, write_index=True, version=114):
        if version != 114:
            raise ValueError("Only Stata 114 supported")
        _stata114(self.reset_index() if write_index else self, path)

    def to_feather(self, path):
        import pyarrow as pa, pyarrow.feather as pf

        pf.write_feather(pa.table({k: v.values for k, v in self.items()}), path)

    def to_orc(self, path):
        import pyarrow as pa, pyarrow.orc as po

        po.write_table(pa.table({k: v.values for k, v in self.items()}), path)

    def to_records(self, index=True):
        arrays = ([self.index.values] if index else []) + [
            s.values for s in self._data.values()
        ]
        return np.rec.fromarrays(
            arrays,
            names=([self.index.name or "index"] if index else [])
            + [str(c) for c in self],
        )

    def to_html(self, buf=None, index=True):
        from html import escape

        def row(values, tag):
            return (
                "<tr>"
                + "".join(
                    "<" + tag + ">" + escape(str(v)) + "</" + tag + ">" for v in values
                )
                + "</tr>"
            )

        return _write(
            buf,
            "<table><thead>"
            + row(([""] if index else []) + list(self), "th")
            + "</thead><tbody>"
            + "".join(row(r, "td") for r in self.itertuples(index, None))
            + "</tbody></table>",
        )

    def to_parquet(self, path, index=None, compression="snappy"):
        import pyarrow as pa, pyarrow.parquet as pq

        d = {k: s.values for k, s in self.items()}
        meta = {}
        if index is True or (index is None and not isinstance(self.index, RangeIndex)):
            for i, k in enumerate(self.index.names):
                key = f"__index_level_{i}__"
                if key in d:
                    raise ValueError(key)
                d[key] = self.index.get_level_values(i).values
                meta[key] = k
        t = pa.table(d)
        pq.write_table(
            t.replace_schema_metadata({b"redframe_index": json.dumps(meta).encode()}),
            path,
            compression=compression,
        )

    def corr(self, method="pearson", min_periods=1, numeric_only=False):
        cols = [k for k in self if not numeric_only or self[k].dtype.kind in "biuf"]
        return DataFrame(
            {
                k: [self[k].corr(self[j], method, min_periods) for j in cols]
                for k in cols
            },
            index=cols,
        )

    def cov(self, min_periods=None, ddof=1, numeric_only=False):
        cols = [k for k in self if not numeric_only or self[k].dtype.kind in "biuf"]
        return DataFrame(
            {k: [self[k].cov(self[j], min_periods, ddof) for j in cols] for k in cols},
            index=cols,
        )

    def select_dtypes(self, include=None, exclude=None):
        def match(t, types):
            return (
                any(
                    np.issubdtype(
                        t, {"number": np.number, "datetime": np.datetime64}.get(v, v)
                    )
                    for v in _list(types)
                )
                if types is not None
                else False
            )

        return self[
            [
                k
                for k in self
                if (include is None or match(self[k].dtype, include))
                and not match(self[k].dtype, exclude)
            ]
        ]

    def stack(self, dropna=True):
        ix = MultiIndex.from_product(
            [self.index, self.columns], [self.index.name, self.columns.name]
        )
        s = Series(self.values.ravel(), index=ix)
        return s.dropna() if dropna else s

    def where(self, cond, other=np.nan):
        return DataFrame(
            {c: s.where(cond[c], other) for c, s in self.items()}, index=self.index
        )

    def mask(self, cond, other=np.nan):
        return DataFrame(
            {c: s.mask(cond[c], other) for c, s in self.items()}, index=self.index
        )

    def insert(self, loc, column, value):
        if column in self:
            raise ValueError("Duplicate column")
        if loc < 0 or loc > len(self.columns):
            raise IndexError(loc)
        items = list(self.items())
        items.insert(loc, (column, Series(value, index=self.index, name=column)))
        self._data = dict(items)
        self.columns = Index(list(self._data))

    def explode(self, column, ignore_index=False):
        values = self[column].explode()
        counts = [
            max(1, len(v)) if isinstance(v, (list, tuple, np.ndarray)) else 1
            for v in self[column]
        ]
        df = self._slice(np.repeat(np.arange(len(self)), counts))
        df[column] = values.values
        return df.reset_index(drop=True) if ignore_index else df

    def join(self, other, how="left", lsuffix="", rsuffix="", sort=False):
        if isinstance(other, Series):
            other = other.to_frame()
        key = "__join_key__"
        while key in self or key in other:
            key += "_"
        a = self.assign(**{key: self.index.values})
        b = other.assign(**{key: other.index.values})
        out = a.merge(
            b, on=key, how=how, suffixes=(lsuffix, rsuffix), sort=sort
        ).set_index(key)
        out.index.name = self.index.name
        out.index.names = [self.index.name]
        return out


_attach_ops(DataFrame)


def _frame_methods():
    for (
        op
    ) in "sum count mean min max std var median prod any all sem skew kurt kurtosis nunique idxmin idxmax quantile".split():

        def reduce(self, *args, axis=0, numeric_only=False, _op=op, **kwargs):
            df = (
                self[[c for c in self if self[c].dtype.kind in "fiub"]]
                if numeric_only
                else self
            )
            if axis in (1, "columns"):
                return df.apply(lambda s: getattr(s, _op)(*args, **kwargs), axis=1)
            return Series(
                [getattr(s, _op)(*args, **kwargs) for _, s in df.items()],
                index=df.columns,
            )

        setattr(DataFrame, op, reduce)
    for (
        op
    ) in "rank cummin cummax abs ffill bfill interpolate cumsum cumprod shift diff pct_change clip replace isin".split():

        def transform(self, *args, _op=op, **kwargs):
            return self._each(lambda s: getattr(s, _op)(*args, **kwargs))

        setattr(DataFrame, op, transform)


_frame_methods()
DataFrame.product = DataFrame.prod
DataFrame.applymap = DataFrame.map
for _cls in (DataFrame, Series):
    _cls.pad = _cls.ffill
    _cls.backfill = _cls.bfill


def _integer(v, name, minimum=0):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= int(v) <= np.iinfo(np.int64).max:
        raise ValueError(f"Invalid {name}")
    return int(v)


def _duration_ns(value):
    if isinstance(value, timedelta):
        result = ((value.days*86400 + value.seconds)*1000000 + value.microseconds)*1000
    elif isinstance(value, np.timedelta64):
        if np.isnat(value):
            raise ValueError("NaT duration")
        result = int(value.astype('timedelta64[ns]').astype(np.int64))
    elif isinstance(value, str):
        m = re.fullmatch(r'\s*(\d*)\s*(D|d|h|min|s|ms|us|ns)\s*', value)
        if not m:
            raise ValueError("Expected a fixed time interval")
        unit = {'d':'D', 'min':'m'}.get(m[2],m[2])
        result = int(m[1] or 1)*int(np.timedelta64(1,unit)/np.timedelta64(1,'ns'))
    else:
        raise ValueError("Expected a duration")
    return _integer(result, "duration")


def _unsigned_order(a):
    if a.dtype.kind == 'u':
        return np.ascontiguousarray(a, dtype=np.uint64)
    if a.dtype.kind in "Mm":
        if np.isnat(a).any():
            raise ValueError("NaT not allowed in ordered keys")
        unit = "datetime64[ns]" if a.dtype.kind == 'M' else "timedelta64[ns]"
        converted = a.astype(unit)
        if not np.array_equal(converted.astype(a.dtype), a):
            raise OverflowError("Dates must fit in nanoseconds")
        a = converted
    return np.ascontiguousarray(a, dtype=np.int64).view(np.uint64) ^ np.uint64(1 << 63)


class Rolling:
    def __init__(self, s, w, m, center=False, step=None, closed=None, on=None, expanding=False):
        if not isinstance(center, (bool, np.bool_)):
            raise ValueError("center must be boolean")
        self.s = s
        self.on = on
        self.expanding = expanding
        self.closed = 'right' if closed is None else closed
        if self.closed not in ('left','right','both','neither'):
            raise ValueError("Invalid closed")
        self.step = 1 if step is None else _integer(step,'step',1)
        self.center = center
        self.time = isinstance(w, (str, timedelta, np.timedelta64))
        self.w = _duration_ns(w) if self.time else _integer(w, "window")
        self.m = (1 if self.time else self.w) if m is None else _integer(m, "min_periods")
        if not self.time and not expanding and self.m > self.w:
            raise ValueError("min_periods exceeds window")
        if on is not None and (s.ndim != 2 or on not in s):
            raise ValueError("Invalid rolling column")
        self.fixed = not (self.time or expanding or center) and self.step == 1 and self.closed == "right" and self.w > 0
        self._limits = None if self.fixed else self._bounds()

    @property
    def start(self):
        if self._limits is None:
            self._limits = self._bounds()
        return self._limits[0]

    @property
    def end(self):
        if self._limits is None:
            self._limits = self._bounds()
        return self._limits[1]

    def _bounds(self):
        n = len(self.s)
        if self.time:
            if self.step != 1:
                raise NotImplementedError("step with durations")
            values = self.s.index.values if self.on is None else self.s[self.on].values
            if values.dtype.kind not in 'Mm':
                raise ValueError("Duration windows require datetime or timedelta labels")
            t = _unsigned_order(values)
            if np.any(t[1:] < t[:-1]):
                if np.any(t[1:] > t[:-1]):
                    raise ValueError("Time labels must be monotone")
                t = ~t
            a = np.empty(n, np.uint64)
            b = np.empty_like(a)
            left = self.closed in ('left','both')
            right = self.closed in ('right','both')
            if self.center:
                # Python integers avoid overflow at nanosecond extremes.
                import bisect
                ticks = [2*int(v) for v in t]
                low = bisect.bisect_left if left else bisect.bisect_right
                high = bisect.bisect_right if right else bisect.bisect_left
                for i,v in enumerate(ticks):
                    a[i] = low(ticks,v-self.w)
                    b[i] = max(int(a[i]),high(ticks,v+self.w))
            else:
                _call('bounds',t,a,b,self.w,int(left),int(right))
            return a,b
        if self.fixed:
            stop = np.arange(1,n+1,dtype=np.uint64)
            start = np.zeros(n, dtype=np.uint64)
            if self.w < n:
                start[self.w:] = stop[:n-self.w]
            return start, stop
        p = np.arange(0,n,self.step,dtype=np.int64)
        if self.expanding:
            return np.zeros(len(p),np.uint64),(p+1).astype(np.uint64)
        end = p+1+((self.w-1)//2 if self.center or self.w==0 else 0)
        start = end-self.w-int(self.closed in ('left','both'))
        end = np.maximum(start,end-int(self.closed in ('left','neither')))
        return start.clip(0,n).astype(np.uint64),end.clip(0,n).astype(np.uint64)

    def _each(self,func):
        index = self.s.index[::self.step]
        if self.s.ndim == 1:
            return Series(func(self.s),index=index,name=self.s.name)
        return DataFrame({k: (s.values[::self.step] if k==self.on else func(s))
                          for k,s in self.s.items()},index=index)

    def _run(self, op, ddof=1):
        def calculate(s):
            if op==1:
                x = np.where(_mask(s.values),np.nan,1.)
            else:
                x = s._float()
                if np.isinf(x).any():
                    x = np.where(np.isinf(x),np.nan,x)
            if self.fixed and op in (5,6) and ddof >= 0:
                return _fixed_windows("fixed_variance",x,self.w,self.m,op,_integer(ddof,"ddof"))
            if self.fixed and op in (0,2):
                return _fixed_windows("window",x,self.w,self.m,int(op==2))
            y = np.empty(len(self.start))
            if op in (0,2):
                _call("range_sum",x,self.start,self.end,y,self.m,int(op==2))
            elif op in (1,3,4):
                _call("extrema",x,self.start,self.end,np.empty(len(x),np.uint64),y,self.m,op)
            elif ddof < 0:
                for i,(l,r) in enumerate(zip(self.start,self.end)):
                    v=x[l:r]
                    v=v[~np.isnan(v)]
                    y[i]=np.nan if len(v)<max(1,self.m) else (v.var(ddof=ddof) if op==5 else v.std(ddof=ddof))
            else:
                _call("variance",x,self.start,self.end,y,self.m,op,_integer(ddof,"ddof"))
            return y
        return self._each(calculate)

    def apply(self, func, raw=False, args=None, kwargs=None):
        def calculate(s):
            a=s._float()
            a=np.where(np.isfinite(a),a,np.nan)
            out=np.full(len(self.start),np.nan)
            for i,(l,r) in enumerate(zip(self.start,self.end)):
                v=a[l:r]
                if int(np.isfinite(v).sum())>=self.m:
                    arg=v.copy() if raw else Series(v.copy(),index=s.index[l:r])
                    out[i]=func(arg,*(args or ()),**(kwargs or {}))
            return out
        return self._each(calculate)

    def quantile(self,q,interpolation="linear"):
        if not 0<=q<=1:
            raise ValueError("q must be between zero and one")
        return self.apply(lambda x: np.nanquantile(x,q,method=interpolation)
                          if np.isfinite(x).any() else np.nan, raw=True)

    def median(self):
        return self.quantile(.5)

    def sum(self): return self._run(0)
    def mean(self): return self._run(2)
    def count(self): return self._run(1)
    def min(self): return self._run(3)
    def max(self): return self._run(4)
    def var(self, ddof=1): return self._run(5,ddof)
    def std(self, ddof=1): return self._run(6,ddof)

LIMIT = 1_000_000


class GroupBy:
    def __init__(self, frame, keys, as_index, sort, dropna, cols=None):
        self.frame, self.keys, self.as_index, self.sort, self.dropna = (
            frame,
            keys,
            as_index,
            sort,
            dropna,
        )
        self.cols = [k for k in frame if k not in keys] if cols is None else cols

    def __getitem__(self, k):
        return GroupBy(self.frame, self.keys, self.as_index, self.sort, self.dropna, k)

    def _plan(self):
        raw = self.frame._keys(self.keys)
        if (
            len(self.keys) == 1
            and self.sort
            and self.dropna
            and raw.dtype == np.float64
        ):
            seen = np.zeros(LIMIT, np.uint8)
            size = _call("keys", raw, seen)
            if size <= LIMIT:
                labels = np.flatnonzero(seen[:size])
                return Index(labels.astype(float), name=self.keys[0]), raw, size, labels

        def valid(k):
            return not self.dropna or not any(
                _na(v) for v in (k if isinstance(k, tuple) else (k,))
            )

        distinct = {_key(v): v for v in raw if valid(v)}
        labels = list(distinct.values())
        if self.sort:
            labels.sort(key=_orderkey)
        lookup = {_key(v): j for j, v in enumerate(labels)}
        codes = np.fromiter((lookup.get(_key(v), np.nan) for v in raw), float, len(raw))
        ix = (
            Index(labels, name=self.keys[0])
            if len(self.keys) == 1
            else MultiIndex.from_tuples(labels, self.keys)
        )
        return ix, codes, len(ix), np.arange(len(ix))

    def __iter__(self):
        ix, codes, _, labels = self._plan()
        for key, j in zip(ix, labels):
            yield key, self.frame._slice(codes == j)

    def cumcount(self,ascending=True):
        _,codes,n,_=self._plan()
        out=np.empty(len(codes))
        _call("group_pos",codes,np.zeros(n,np.uint64),out,int(not ascending))
        if not np.isnan(out).any():
            out=out.astype(np.int64)
        return Series(out,index=self.frame.index)

    def ngroup(self,ascending=True):
        ix,codes,n,labels=self._plan()
        ids=np.empty(n,np.int64)
        ids[labels]=np.arange(len(ix)) if ascending else np.arange(len(ix))[::-1]
        ok=~np.isnan(codes)
        out=np.full(len(codes),np.nan)
        out[ok]=ids[codes[ok].astype(np.int64)]
        return Series(out if not ok.all() else out.astype(np.int64),index=self.frame.index)

    @property
    def ngroups(self):
        return len(self._plan()[0])

    def _end_rows(self,n,tail):
        pos=self.cumcount(ascending=(not tail) if n>=0 else tail).values
        keep=pos<n if n>=0 else pos>=-n
        result=self.frame._slice(keep)
        return result if self.cols==[k for k in self.frame if k not in self.keys] else result[self.cols]

    def head(self,n=5):return self._end_rows(n,False)
    def tail(self,n=5):return self._end_rows(n,True)

    def _scan(self,op,skipna):
        _,codes,n,_=self._plan()
        def scan(k):
            s=self.frame[k]
            if s.dtype.kind in "iu" and s._nullable is None:
                # Keep exact integer values until missing output requires promotion.
                result=np.zeros(len(s),dtype=s.dtype)
                states={}
                for i,key in enumerate(codes):
                    if np.isnan(key):continue
                    value=s.values[i]
                    if key in states:
                        value=(operator.add,operator.mul,min,max)[op](states[key],value)
                    states[key]=value
                    result[i]=value
                if np.isnan(codes).any():
                    result=result.astype(float)
                    result[np.isnan(codes)]=np.nan
                return result
            out=np.empty(len(s))
            _call("group_scan",s._float(),codes,np.zeros(n),np.zeros(n),
                  np.zeros(n,np.uint8),out,op,int(skipna))
            return out
        if not isinstance(self.cols,list):
            return Series(scan(self.cols),index=self.frame.index,name=self.cols)
        return DataFrame({k:scan(k) for k in self.cols},index=self.frame.index)

    def cumsum(self,skipna=True):return self._scan(0,skipna)
    def cumprod(self,skipna=True):return self._scan(1,skipna)
    def cummin(self,skipna=True):return self._scan(2,skipna)
    def cummax(self,skipna=True):return self._scan(3,skipna)
    def var(self,ddof=1,numeric_only=False):
        return self._run(6,ddof=ddof,numeric_only=numeric_only)
    def std(self,ddof=1,numeric_only=False):
        return self._run(5,ddof=ddof,numeric_only=numeric_only)
    def sum(self,numeric_only=False,min_count=0):
        return self._run(0,min_count=min_count,numeric_only=numeric_only)

    def _run(self, op, ddof=1, min_count=0, numeric_only=False):
        if (op == 0 and min_count <= 0 and self.as_index and self.sort and self.dropna
                and len(self.keys) == 1 and len(self.frame) >= 512):
            raw = self.frame[self.keys[0]]
            cols = _list(self.cols)
            if (raw.values.dtype == np.float64 and cols and
                    all(self.frame[c].values.dtype == np.float64 for c in cols)):
                capacity = min(LIMIT, max(4096, len(self.frame) // 16))
                seen = np.zeros(capacity, np.uint8)
                first = np.zeros(capacity)
                size = _call("dense_sum", raw.values, self.frame[cols[0]].values, seen, first)
                if size <= capacity:
                    labels = np.flatnonzero(seen[:size])
                    index = Index(labels.astype(float), name=self.keys[0])
                    if not isinstance(self.cols, list):
                        return Series(first[labels], index=index, name=self.cols)
                    result = {cols[0]: first[labels]}
                    for col in cols[1:]:
                        buf = np.zeros(size)
                        _call("sum_by_key", raw.values, self.frame[col].values, buf)
                        result[col] = buf[labels]
                    return DataFrame(result, index=index)
        ix, codes, n, labels = self._plan()

        def agg(k):
            s = self.frame[k]
            if op in (5,6) and ddof>=0:
                out=np.zeros(n)
                _call("group_stats",s._float(),codes,np.zeros(n),out,
                      np.zeros(n,np.uint64),_integer(ddof,"ddof"),int(op==5))
                return out[labels]
            if (
                op < 5
                and s.dtype.kind in "fiub"
                and not (s.dtype.kind in "iu" and op in (0, 3, 4))
            ):
                y = np.zeros(n)
                counts=np.zeros(n,np.uint64)
                _call("group",s._float(),codes,y,counts,op)
                if min_count>0:y[counts<min_count]=np.nan
                v = y if n == len(ix) else y[labels]
                return v.astype(np.int64) if op == 1 else v
            method = [
                "sum",
                "count",
                "mean",
                "min",
                "max",
                "std",
                "var",
                "median",
                "nunique",
                "first",
                "last",
                "prod",
            ][op]
            bins = {j: [] for j in labels}
            for i, j in enumerate(codes):
                if not np.isnan(j):
                    bins[int(j)].append(i)

            def one(rows):
                col = s._slice(np.array(rows, int))
                if method in ("first", "last"):
                    col = col.dropna()
                    return (
                        col.values[0 if method == "first" else -1]
                        if len(col)
                        else np.nan
                    )
                if op in (5,6):return getattr(col,method)(ddof=ddof)
                if op==0:return col.sum(min_count=min_count)
                return getattr(col, method)()

            return [one(bins[j]) for j in labels]

        if not isinstance(self.cols, list) and self.as_index:
            return Series(agg(self.cols), index=ix, name=self.cols)
        out = DataFrame({k:agg(k) for k in _list(self.cols)
                         if not numeric_only or self.frame[k].dtype.kind in "fiub"},index=ix)
        return out if self.as_index else out.reset_index()

    def size(self):
        ix, codes, n, labels = self._plan()
        counts = np.bincount(codes[~np.isnan(codes)].astype(int), minlength=n)[labels]
        s = Series(counts, index=ix)
        return s if self.as_index else s.to_frame("size").reset_index()

    def agg(self, func=None, **named):
        if named:
            if func is not None:raise TypeError("Choose named or positional aggregations")
            base=GroupBy(self.frame,self.keys,True,self.sort,self.dropna)
            result=DataFrame({k:base[col].agg(method) for k,(col,method) in named.items()})
            return result if self.as_index else result.reset_index()
        if isinstance(func, dict):
            return DataFrame({k: self[k].agg(v) for k, v in func.items()})
        if isinstance(func, list):
            return DataFrame({k: self.agg(k) for k in func})
        if callable(func):
            ix, codes, n, labels = self._plan()
            return Series(
                [func(self.frame[self.cols]._slice(codes == j)) for j in labels],
                index=ix,
            )
        return getattr(self, func)()

    aggregate = agg

    def transform(self, func):
        if isinstance(func,str) and func in ("cumsum","cumprod","cummin","cummax","cumcount","ngroup"):
            return getattr(self,func)()
        ix, codes, n, labels = self._plan()
        lookup = np.full(n, len(ix), np.uint64)
        lookup[labels] = np.arange(len(ix))
        ids = np.full(len(codes), len(ix), np.uint64)
        ok = ~np.isnan(codes)
        ids[ok] = lookup[codes[ok].astype(int)]
        a = self.agg(func)
        if isinstance(a, Series):
            return Series(_take(a.values, ids), index=self.frame.index, name=a.name)
        return DataFrame(
            {k: _take(s.values, ids) for k, s in a.items()}, index=self.frame.index
        )


for _i, _method in enumerate(
    "sum count mean min max std var median nunique first last prod".split()
):
    if not hasattr(GroupBy,_method):
        setattr(GroupBy, _method, lambda self, op=_i: self._run(op))


def _join_indices(a, b, how):
    if how == "right":
        r, l = _join_indices(b, a, "left")
        return l, r
    keep = {"inner": 0, "left": 1, "outer": 2}[how]
    lookup = {}
    x = _codes(a, lookup)
    y = _codes(b, lookup)
    heads = np.zeros(len(lookup), np.uint64)
    links = np.empty(len(y), np.uint64)
    used = np.zeros(len(y), np.uint8)
    n = _call("chain", x, y, heads, links, used, keep)
    l, r = np.empty(n, np.uint64), np.empty(n, np.uint64)
    _call("pairs", x, heads, links, used, l, r, keep)
    # pandas 2.2.3 uses the inverse group permutation when the result
    # happens to have exactly as many rows as the left side.
    if how == "inner" and n == len(a) and not np.array_equal(l, np.arange(n)):
        order = np.argsort(x[l], kind="stable")[
            np.argsort(np.argsort(x, kind="stable"))
        ]
        l, r = l[order], r[order]
    return l, r


def _left_value_table(keys, values):
    # Restrict conversion to a compact range where integer keys are exactly
    # representable. Bounding the table by cardinality also avoids allocating
    # megabytes for a handful of sparse right keys.
    if not len(keys) or len(keys) > LIMIT:
        return None
    lo, hi = keys.min(), keys.max()
    if not (-LIMIT <= lo <= hi <= LIMIT):
        return None
    capacity = int(hi) - int(lo) + 1
    if capacity > min(LIMIT, max(4096, 8 * len(keys))):
        return None
    bias = float((1 << 52) - int(lo))
    table = np.full(capacity, np.nan)
    seen = np.zeros(capacity, np.uint8)
    if _call("left_table", keys.astype(np.float64, copy=False), values, seen, table, bias):
        return None
    return table, bias


def _left_project(left, keys, plan, names):
    # Copy the independent left columns and gather the one right value
    # directly, without materializing a row index for every left key.
    table, bias = plan
    sources = [s.values for _, s in left.items()]
    copies = [np.empty_like(x) for x in sources]
    out = np.empty(len(keys))

    def gather(bounds):
        section = slice(*bounds)
        part = keys[section].astype(np.float64, copy=False)
        _call("left_values", part, table, out[section], bias)
        for src, dst in zip(sources, copies):
            dst[section] = src[section]

    if _workers > 1 and len(keys) >= 262144:
        _run_jobs(gather, _partitions(len(keys)))
    else:
        gather((0, len(keys)))
    return DataFrame(dict(zip(names, copies + [out])),copy=False)


def merge(
    left,
    right,
    how="inner",
    on=None,
    left_on=None,
    right_on=None,
    suffixes=("_x", "_y"),
    sort=False,
    indicator=False,
    validate=None,
):
    if how not in ("inner","left","right","outer","cross"):raise ValueError("Unknown merge type")
    if on is not None and (left_on is not None or right_on is not None):
        raise ValueError("on conflicts with left_on/right_on")
    if (left_on is None)!=(right_on is None):
        raise ValueError("Both merge keys required")
    if how=="cross" and (on is not None or left_on is not None):
        raise ValueError("Cross merge cannot specify keys")
    if indicator:
        indicator_name="_merge" if indicator is True else indicator
        if not isinstance(indicator_name,str) or indicator_name in left or indicator_name in right:
            raise ValueError("Invalid or conflicting indicator column")
    if on is None and left_on is None and how != "cross":
        on = [k for k in left if k in right]
    lk, rk = (
        (_list(on), _list(on)) if on is not None else (_list(left_on), _list(right_on))
    )
    plan = None
    if how == "cross":
        lk, rk = [], []
        l = np.repeat(np.arange(len(left), dtype=np.uint64), len(right))
        r = np.tile(np.arange(len(right), dtype=np.uint64), len(left))
    else:
        if not lk or len(lk) != len(rk):
            raise ValueError("Invalid merge keys")
        a, b = left._keys(lk), right._keys(rk)
        if validate is not None:
            v = {
                "1:1": "one_to_one",
                "m:1": "many_to_one",
                "1:m": "one_to_many",
                "m:m": "many_to_many",
            }.get(validate, validate)
            if v not in ("one_to_one", "one_to_many", "many_to_one", "many_to_many"):
                raise ValueError(validate)
            if (v.startswith("one") and _duplicates(a, "first").any()) or (
                v.endswith("one") and _duplicates(b, "first").any()
            ):
                raise ValueError("Nonunique merge keys")
        simple_left = how == "left" and len(lk) == 1 and not sort and not indicator
        if simple_left and a.dtype == b.dtype and (a.dtype == np.float64 or a.dtype.kind in "iu"):
            payload = [s.values for k, s in right.items() if not (k == lk[0] == rk[0])]
            if len(payload) == 1 and payload[0].dtype == np.float64:
                plan = _left_value_table(b, payload[0])
        if plan is not None:
            l = r = None
        elif simple_left and a.dtype == b.dtype == np.float64:
            r = np.empty(len(a), np.uint64)
            # A table sized to the largest right key is sufficient. The
            # native lookup bounds-checks each left key before indexing.
            largest = b.max() if 0 < len(b) < LIMIT else LIMIT-1
            capacity = int(largest)+1 if 0 <= largest < LIMIT else 0
            if capacity and not _call("match", a, b, np.zeros(capacity, np.uint64), r):
                l = None
            else:
                l, r = _join_indices(a, b, how)
        else:
            l, r = _join_indices(a, b, how)
    same = {k for k, j in zip(lk, rk) if k == j}
    overlap = (set(left) & set(right)) - same

    def label(k, i):
        return str(k) + suffixes[i] if k in overlap and suffixes[i] else k

    names=[label(k,0) for k in left]+[label(k,1) for k in right if k not in same]
    if len(set(names))!=len(names) or (indicator and indicator_name in names):
        raise ValueError("Merge creates duplicate column names")
    if plan is not None:
        return _left_project(left, a, plan, names)
    out = {}
    for k, s in left.items():
        v = s.values.copy() if l is None else _take(s.values, l)
        if k in same and how in ("right", "outer"):
            absent = l >= len(left)
            if absent.any():
                if s.values.dtype == right[k].values.dtype:
                    v = np.empty(len(l), s.values.dtype)
                    v[~absent] = s.values[l[~absent]]
                v[absent] = right[k].values[r[absent]]
        out[label(k, 0)] = v
    for k, s in right.items():
        if k not in same:
            c = label(k, 1)
            if c in out:
                raise ValueError("Overlapping column names")
            out[c] = _take(s.values, r)
    if indicator:
        out["_merge" if indicator is True else indicator] = np.where(
            l >= len(left), "right_only", np.where(r >= len(right), "left_only", "both")
        )
    df = DataFrame(out)
    if (sort or how == "outer") and lk:
        df = df.sort_values([label(k, 0) for k in lk], ignore_index=True)
    return df


def concat(objs, axis=0, ignore_index=False, join="outer"):
    objs = list(objs)
    if not objs:
        raise ValueError("No objects")
    if axis in (1, "columns"):
        idx = objs[0].index
        if not all(idx.equals(o.index) for o in objs):
            idx = Index(list(dict.fromkeys(k for obj in objs for k in obj.index)))
            if join == "inner":
                idx = Index([k for k in idx if all(k in o.index for o in objs)])
        parts, labels = [], []
        for i, obj in enumerate(objs):
            if isinstance(obj, Series):
                obj = obj.to_frame(i if obj.name is None else obj.name)
            for k, s in obj.items():
                labels.append(len(parts) if ignore_index else k)
                parts.append(s if s.index.equals(idx) else s.reindex(idx))
        return DataFrame._from_parts(parts,idx,labels)
    idx = None if ignore_index else [k for obj in objs for k in obj.index]
    if all(isinstance(obj, Series) for obj in objs):
        return Series(
            np.concatenate([s.values for s in objs]),
            index=idx,
            name=objs[0].name if all(o.name == objs[0].name for o in objs) else None,
        )
    cols = list(dict.fromkeys(c for o in objs for c in o))
    if join == "inner":
        cols = [c for c in cols if all(c in o for o in objs)]
    return DataFrame(
        {
            c: np.concatenate(
                [o[c].values if c in o else np.full(len(o), np.nan) for o in objs]
            )
            for c in cols
        },
        index=idx,
    )


def melt(
    frame,
    id_vars=None,
    value_vars=None,
    var_name=None,
    value_name="value",
    ignore_index=True,
):
    ids = [] if id_vars is None else _list(id_vars)
    cols = (
        [c for c in frame if c not in ids] if value_vars is None else _list(value_vars)
    )
    data = {c: np.tile(frame[c].values, len(cols)) for c in ids}
    data[var_name or "variable"] = np.repeat(cols, len(frame))
    data[value_name] = np.concatenate([frame[c].values for c in cols]) if cols else []
    return DataFrame(
        data, index=None if ignore_index else np.tile(frame.index.values, len(cols))
    )


def pivot(data, columns, index=None, values=None):
    rows = data.index if index is None else data[index].values
    keys = sorted(set(rows), key=_orderkey)
    cols = sorted(set(data[columns]), key=_orderkey)
    lookup = {}
    for i, k in enumerate(zip(rows, data[columns])):
        if k in lookup:
            raise ValueError("Duplicate pivot keys")
        lookup[k] = i
    vals = (
        [c for c in data if c not in (index, columns)]
        if values is None
        else _list(values)
    )
    d = {}
    multi = values is None or isinstance(values, list)
    for v in vals:
        for c in cols:
            d[(v, c) if multi else c] = _take(
                data[v].values, [lookup.get((k, c), len(data)) for k in keys]
            )
    headers = (
        MultiIndex.from_tuples(d, [None, columns])
        if multi
        else Index(cols, name=columns)
    )
    return DataFrame(d, index=Index(keys, name=index), columns=headers)


def pivot_table(data, values, index, columns, aggfunc="mean", fill_value=None):
    df = data.groupby([index, columns])[values].agg(aggfunc).reset_index()
    out = pivot(df, columns, index, values)
    return out.fillna(fill_value) if fill_value is not None else out


class Strings:
    def __init__(self, s):
        self.s = s

    def _apply(self, f, na=None):
        return self.s._new([f(v) if isinstance(v, str) else na for v in self.s])

    def len(self):
        return self._apply(len, np.nan)

    def lower(self):
        return self._apply(str.lower)

    def upper(self):
        return self._apply(str.upper)

    def title(self):
        return self._apply(str.title)

    def capitalize(self):
        return self._apply(str.capitalize)

    def casefold(self):
        return self._apply(str.casefold)

    def strip(self, to_strip=None):
        return self._apply(lambda v: v.strip(to_strip))

    def lstrip(self, to_strip=None):
        return self._apply(lambda v: v.lstrip(to_strip))

    def rstrip(self, to_strip=None):
        return self._apply(lambda v: v.rstrip(to_strip))

    def contains(self, pat, case=True, flags=0, na=None, regex=True):
        if regex:
            rx = re.compile(pat, flags if case else flags | re.I)
            return self._apply(lambda v: rx.search(v) is not None, na)
        return self._apply(lambda v: pat in v if case else pat.lower() in v.lower(), na)

    def startswith(self, pat, na=None):
        return self._apply(lambda v: v.startswith(pat), na)

    def endswith(self, pat, na=None):
        return self._apply(lambda v: v.endswith(pat), na)

    def replace(self, pat, repl, n=-1, regex=False):
        return self._apply(
            lambda v: (
                re.sub(pat, repl, v, count=max(0, n))
                if regex
                else v.replace(pat, repl, n)
            )
        )

    def slice(self, start=None, stop=None, step=None):
        return self._apply(lambda v: v[start:stop:step])

    def split(self, pat=None, n=-1, expand=False):
        a = self._apply(lambda v: v.split(pat, n))
        if not expand:
            return a
        w = max((len(row) for row in a if row), default=0)
        return DataFrame(
            [(row or []) + [None] * (w - len(row or [])) for row in a],
            index=self.s.index,
        )

    def get(self, i):
        return self.s.map(
            lambda v: v[i] if v is not None and -len(v) <= i < len(v) else np.nan
        )

    def __getitem__(self, k):
        return (
            self.slice(k.start, k.stop, k.step) if isinstance(k, slice) else self.get(k)
        )

    def count(self, pat):
        return self._apply(lambda v: len(re.findall(pat, v)), np.nan)


def to_datetime(arg, errors="raise", format=None, unit=None):
    def one(x):
        if _na(x):
            return NaT
        try:
            if format is not None:
                x = datetime.strptime(x, format)
            elif isinstance(x, str) and "/" in x:
                x = datetime.strptime(x, "%Y/%m/%d" if x.find("/") == 4 else "%m/%d/%Y")
            elif isinstance(x, str) and re.fullmatch("[0-9]{8}", x):
                x = datetime.strptime(x, "%Y%m%d")
            if isinstance(x, (int, np.integer)):
                x = np.datetime64(int(x), unit or "ns")
            return np.datetime64(x, "ns")
        except (ValueError, TypeError):
            if errors == "coerce":
                return NaT
            raise

    if np.isscalar(arg) or isinstance(arg, datetime):
        return one(arg)
    a = np.array([one(x) for x in arg], dtype="datetime64[ns]")
    return arg._new(a) if isinstance(arg, Series) else Index(a)


def date_range(start=None, end=None, periods=None, freq="D", name=None, tz=None):
    m = re.fullmatch(r"(\d+)?(D|h|min|s|ms|us|ns)", freq)
    if not m:
        raise ValueError("Expected fixed frequency")
    step = np.timedelta64(int(m[1] or 1), {"min": "m"}.get(m[2], m[2]))
    if start is None:
        start = to_datetime(end) - (periods - 1) * step
    start = to_datetime(start)
    if periods is None:
        periods = max(0, int((to_datetime(end) - start) // step) + 1)
    result = DatetimeIndex(start + np.arange(periods) * step, name=name, freq=freq)
    if tz is None:
        return result
    from zoneinfo import ZoneInfo
    from datetime import timezone
    zone = ZoneInfo(tz) if isinstance(tz, str) else tz
    local_start = start.astype("datetime64[us]").item().replace(tzinfo=zone)
    if m[2] == "D":
        return Index([Timestamp(v, tz=zone) for v in result], name=name)
    utc = local_start.astimezone(timezone.utc)
    return Index([(utc + i*step.astype("timedelta64[us]").item()).astimezone(zone) for i in range(periods)], name=name)


class Dates:
    def _round_time(self, freq, mode):
        width = _duration_ns(freq)
        if width <= 0:
            raise ValueError("Expected a positive frequency")
        unit, scale = np.datetime_data(self.s.values.dtype)
        tick = scale * int(np.timedelta64(1, unit) / np.timedelta64(1, "ns"))
        if not tick or (width >= tick and width % tick):
            raise ValueError("Incompatible resolution")
        if width < tick:
            return self.s.copy()
        step = width // tick
        data = self.s.values.copy()
        if step >= 1 << 63 or _call("round_time", data.view("u8"), step, ("round","floor","ceil").index(mode)):
            raise OverflowError("Datetime out of bounds")
        return self.s._new(data)

    def round(self, freq):
        return self._round_time(freq, "round")

    def floor(self, freq):
        return self._round_time(freq, "floor")

    def ceil(self, freq):
        return self._round_time(freq, "ceil")

    def __init__(self, s):
        if s.dtype.kind != "M":
            raise AttributeError("Expected datetime64")
        self.s = s

    def _apply(self, f):
        return self.s._new(
            [np.nan if _na(v) else f(v.astype("datetime64[us]").item()) for v in self.s]
        )

    def strftime(self, format):
        return self._apply(lambda v: v.strftime(format))

    def normalize(self):
        return self.s._new(
            self.s.values.astype("datetime64[D]").astype("datetime64[ns]")
        )

    @property
    def dayofweek(self):
        return self._apply(datetime.weekday)

    weekday = dayofweek

    @property
    def quarter(self):
        return self._apply(lambda x: (x.month - 1) // 3 + 1)

    @property
    def dayofyear(self):
        return self._apply(lambda x: x.timetuple().tm_yday)


for _field in "year month day hour minute second microsecond".split():
    setattr(
        Dates,
        _field,
        property(lambda self, k=_field: self._apply(lambda x: getattr(x, k))),
    )


def _format_rows(rows, headers, tablefmt, floatfmt="g", **kwargs):
    if kwargs or tablefmt not in ("plain", "pipe"):
        from tabulate import tabulate
        return tabulate(rows, headers=headers, tablefmt=tablefmt, floatfmt=floatfmt, **kwargs)
    def cell(v):
        text = format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
        return text.replace("|", r"\|").replace("\n", "<br>") if tablefmt == "pipe" else text
    lines = ([list(map(str, headers))] if headers else []) + [[cell(v) for v in row] for row in rows]
    if not lines:
        return ""
    widths = [max(3, max(map(len, col))) for col in zip(*lines)]
    def render(line):
        fields = [v.rjust(w) for v, w in zip(line, widths)]
        return "| " + " | ".join(fields) + " |" if tablefmt == "pipe" else "  ".join(fields)
    result = list(map(render, lines))
    if tablefmt == "pipe" and headers:
        result.insert(1, "|" + "|".join("-" * (w+2) for w in widths) + "|")
    return "\n".join(result)


def _write(path, text):
    if path is None:
        return text
    if hasattr(path, "write"):
        path.write(text)
    else:
        Path(path).write_text(text, encoding="utf8")


def _infer(col):
    vals = [v for v in col if not _na(v)]
    if not vals:
        return np.full(len(col), np.nan)
    if all(isinstance(v, str) and v.lower() in ("true", "false") for v in vals):
        return (
            [v.lower() == "true" if not _na(v) else np.nan for v in col]
            if len(vals) == len(col)
            else _obj([v.lower() == "true" if not _na(v) else np.nan for v in col])
        )
    if len(vals) == len(col):
        try:
            return np.asarray(col, dtype=np.int64)
        except (ValueError, TypeError, OverflowError):
            pass
    try:
        return np.asarray(col, dtype=float)
    except (ValueError, TypeError):
        return _obj(col)


def to_numeric(arg, errors="raise"):
    if np.isscalar(arg):
        try:
            return (
                int(arg)
                if isinstance(arg, str) and re.fullmatch("[+-]?[0-9]+", arg)
                else float(arg)
            )
        except ValueError:
            if errors == "coerce":
                return np.nan
            raise
    v = np.array([np.nan if _na(x) else to_numeric(x, errors) for x in arg])
    return arg._new(v) if isinstance(arg, Series) else v


def read_csv(
    filepath_or_buffer,
    sep=",",
    header="infer",
    names=None,
    index_col=None,
    usecols=None,
    dtype=None,
    na_values=None,
    keep_default_na=True,
    parse_dates=None,
    nrows=None,
    encoding="utf-8",
    quotechar='"',
    skiprows=0,
):
    raw = (
        filepath_or_buffer.read()
        if hasattr(filepath_or_buffer, "read")
        else Path(filepath_or_buffer).read_bytes()
    )
    if isinstance(raw, str):
        raw = raw.encode(encoding)
    if len(sep.encode(encoding)) != 1 or len(quotechar.encode(encoding)) != 1:
        raise ValueError("Single byte separator and quote required")
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    marks = np.zeros(len(raw), np.uint8)
    if _call("csv", np.frombuffer(raw, np.uint8), marks, ord(sep), ord(quotechar)):
        raise ValueError("Unclosed quotation")

    def rows():
        row = []
        start = 0
        for i in np.append(np.flatnonzero(marks), len(raw)):
            mark = marks[i] if i < len(raw) else 2
            if mark != 3 and (start != i or row or mark == 1):
                text = raw[start:i].decode(encoding)
                if text.startswith(quotechar) and text.endswith(quotechar):
                    text = text[1:-1].replace(quotechar * 2, quotechar)
                row.append(text)
                if mark == 2:
                    yield row
                    row = []
            start = i + 1

    stream = rows()
    for _ in range(skiprows):
        next(stream, None)
    if header == 0 or header == "infer" and names is None:
        labels = next(stream, None)
        if labels is None:
            raise ValueError("No columns")
        if names is None:
            names = labels
    if names is None:
        from itertools import chain

        first = next(stream, None)
        if first is None:
            raise ValueError("No columns")
        names = list(range(len(first)))
        stream = chain([first], stream)
    nulls = (
        {"", "NA", "NULL", "null", "NaN", "nan", "N/A", "None", "<NA>", "#N/A"}
        if keep_default_na
        else set()
    )
    if na_values is not None:
        nulls.update(_list(na_values))
    cols = {
        k: []
        for j, k in enumerate(names)
        if usecols is None or k in usecols or j in usecols
    }
    if len(set(names)) != len(names):
        raise ValueError("Duplicate column names")
    for j, row in enumerate(stream):
        if nrows is not None and j >= nrows:
            break
        if len(row) > len(names):
            raise ValueError("Too many fields")
        for k, v in zip(names, row + [""] * (len(names) - len(row))):
            if k in cols:
                cols[k].append(np.nan if v in nulls else v)
    for k, v in cols.items():
        typ = dtype.get(k) if isinstance(dtype, dict) else dtype
        if parse_dates is not None and k in parse_dates:
            cols[k] = to_datetime(v).values
        elif typ is not None:
            cols[k] = _array(v, typ)
        else:
            cols[k] = _infer(v)
    df = DataFrame(cols)
    if index_col is not None and index_col is not False:
        return df.set_index(
            names[index_col] if isinstance(index_col, int) else index_col
        )
    return df


def read_parquet(path, columns=None):
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=columns)
    meta = t.schema.metadata or {}
    idx = json.loads(meta.get(b"redframe_index", b"{}"))
    if b"pandas" in meta:
        info = json.loads(meta[b"pandas"])
        idx = {
            k: next((c["name"] for c in info["columns"] if c["field_name"] == k), k)
            for k in info["index_columns"]
            if isinstance(k, str)
        }
    df = DataFrame({k: t[k].to_numpy(zero_copy_only=False) for k in t.column_names})
    if idx and all(k in df for k in idx):
        df = df.set_index(list(idx))
        df.index.names = list(idx.values())
        if len(idx) == 1:
            df.index.name = df.index.names[0]
    return df


def read_json(path_or_buf, orient=None, lines=False):
    text = (
        path_or_buf.read()
        if hasattr(path_or_buf, "read")
        else Path(path_or_buf).read_text()
    )
    d = (
        [json.loads(line) for line in text.splitlines() if line.strip()]
        if lines
        else json.loads(text)
    )
    if orient == "split":
        return DataFrame(**d)
    if orient == "index":
        return DataFrame.from_dict(d, orient="index")
    if isinstance(d, dict) and d and all(isinstance(v, dict) for v in d.values()):
        return DataFrame(
            {
                k: Series({int(i) if i.isdigit() else i: v for i, v in col.items()})
                for k, col in d.items()
            }
        )
    return DataFrame(d)


class EWM:
    def __init__(self, obj, alpha, minimum, adjust, ignore):
        self.obj = obj
        self.params = (alpha, minimum, int(adjust), int(ignore))

    def mean(self):
        def calculate(s):
            y = np.empty(len(s))
            _call("ewm", s._float(), y, *self.params)
            return s._new(y)

        return calculate(self.obj) if self.obj.ndim == 1 else self.obj._each(calculate)


class Categorical:
    def __init__(self, values, categories=None, ordered=False):
        values = list(values)
        self.categories = Index(
            sorted(set(v for v in values if not _na(v)))
            if categories is None
            else categories
        )
        self.ordered = ordered
        if not self.categories.is_unique:
            raise ValueError("Categories must be unique")
        self.codes = self.categories.get_indexer(values)
        self.values = _take(self.categories.values, self.codes.astype(np.uint64))

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


def factorize(values, sort=False):
    keys = list(dict.fromkeys(x for x in values if not _na(x)))
    if sort:
        keys.sort()
    ix = Index(keys)
    return ix.get_indexer(values), (
        ix if isinstance(values, (Series, Index)) else ix.values
    )


def unique(values):
    return Series(values).unique()


def value_counts(values, **kwargs):
    return Series(values).value_counts(**kwargs)


def merge_asof(
    left,
    right,
    on,
    direction="backward",
    tolerance=None,
    allow_exact_matches=True,
    suffixes=("_x", "_y"),
):
    a, b = left[on], right[on]
    if a.dtype!=b.dtype or a.dtype.kind not in "iufMm":
        raise TypeError("Expected matching numeric, datetime or duration keys")
    if a.hasnans or b.hasnans or not a.is_monotonic_increasing or not b.is_monotonic_increasing:
        raise ValueError("Expected sorted non-null keys")
    if not isinstance(allow_exact_matches,(bool,np.bool_)):
        raise ValueError("Invalid allow_exact_matches")
    mode=["backward", "forward", "nearest"].index(direction)
    ix = np.empty(len(a), np.uint64)
    if a.dtype.kind=="f":
        tol=np.inf if tolerance is None else float(tolerance)
        if not tol>=0:raise ValueError("Invalid tolerance")
        _call("asof",a._float(),b._float(),ix,mode,int(allow_exact_matches),tol)
    else:
        if tolerance is None:
            tol=(1<<64)-1
        elif a.dtype.kind in 'Mm':
            tol=_duration_ns(tolerance)
        else:
            tol=_integer(tolerance,"tolerance")
        _call("asof64",_unsigned_order(a.values),_unsigned_order(b.values),ix,
              mode,int(allow_exact_matches),tol)
    overlap = (set(left) & set(right)) - {on}
    out = {k + suffixes[0] if k in overlap else k: s.values for k, s in left.items()}
    out.update(
        {
            k + suffixes[1] if k in overlap else k: _take(s.values, ix)
            for k, s in right.items()
            if k != on
        }
    )
    return DataFrame(out)


def _ident(k):
    return '"' + str(k).replace('"', '""') + '"'


def read_sql_query(sql, con, index_col=None, params=None):
    c = con.execute(sql, () if params is None else params)
    df = DataFrame(c.fetchall(), columns=[d[0] for d in c.description])
    return df.set_index(index_col) if index_col is not None else df


def read_sql_table(table_name, con, index_col=None):
    return read_sql_query("SELECT * FROM " + _ident(table_name), con, index_col)


def read_sql(sql, con, **kw):
    if con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (sql,)
    ).fetchone():
        return read_sql_table(sql, con, **kw)
    return read_sql_query(sql, con, **kw)


def read_excel(io, sheet_name=0, header=0, index_col=None):
    import openpyxl

    book = openpyxl.load_workbook(io, read_only=True, data_only=True)
    try:
        ws = (
            book.worksheets[sheet_name]
            if isinstance(sheet_name, int)
            else book[sheet_name]
        )
        rows = list(ws.values)
        df = DataFrame(
            rows if header is None else rows[header + 1 :],
            columns=None if header is None else list(rows[header]),
        )
        return (
            df.set_index(
                df.columns[index_col] if isinstance(index_col, int) else index_col
            )
            if index_col is not None
            else df
        )
    finally:
        book.close()


def read_table(path, sep="\t", **kwargs):
    return read_csv(path, sep=sep, **kwargs)


def read_feather(path, columns=None):
    import pyarrow.feather as pf

    return DataFrame(pf.read_table(path, columns=columns).to_pydict())


def read_orc(path, columns=None):
    import pyarrow.orc as po

    return DataFrame(po.read_table(path, columns=columns).to_pydict())


def json_normalize(data, sep="."):
    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            name = prefix + k
            if isinstance(v, dict):
                out.update(flat(v, name + sep))
            else:
                out[name] = v
        return out

    return DataFrame([flat(row) for row in _list(data)])


def get_dummies(
    data,
    prefix=None,
    prefix_sep="_",
    dummy_na=False,
    columns=None,
    drop_first=False,
    dtype=bool,
):
    single = not isinstance(data, DataFrame)
    df = Series(data).to_frame() if single else data
    cols = columns or [k for k, s in df.items() if single or s.dtype.kind == "O"]
    out = {k: s.values for k, s in df.items() if k not in cols}
    for i, k in enumerate(cols):
        s = df[k]
        labels = sorted(s.dropna().unique())
        if dummy_na:
            labels.append(np.nan)
        pre = (
            (None if single else k)
            if prefix is None
            else prefix[i] if isinstance(prefix, list) else prefix
        )
        for label in labels[int(drop_first) :]:
            key = label if pre is None else str(pre) + prefix_sep + str(label)
            out[key] = (s.isna().values if _na(label) else s.values == label).astype(
                dtype
            )
    return DataFrame(out, index=df.index)


def crosstab(index, columns, normalize=False):
    a, b = Series(index), Series(columns)
    df = DataFrame({"row_0": a.values, "col_0": b.values, "n": np.ones(len(a), int)})
    table = df.pivot_table(
        index="row_0", columns="col_0", values="n", aggfunc="sum", fill_value=0
    ).astype(int)
    return table / table.values.sum() if normalize else table


class Resample:
    def __init__(self, obj, idx, rule):
        if idx.dtype.kind != "M":
            raise TypeError("Expected datetime index")
        self.obj = obj
        self.labels = date_range(
            idx.min().astype("datetime64[D]"), idx.max(), freq=rule
        )
        codes = np.searchsorted(self.labels.values, idx, side="right") - 1
        self.offset = int(codes.min())
        self.keys = codes - self.offset

    def agg(self, op):
        def reduce(s):
            grouped = s.groupby(self.keys).agg(op)
            labels = self.labels[self.offset :]
            aligned = grouped.reindex(range(len(labels)))
            if op in ("sum", "count"):
                aligned = aligned.fillna(0)
            return Series(aligned.values, index=labels, name=s.name)

        return (
            reduce(self.obj)
            if self.obj.ndim == 1
            else DataFrame({k: reduce(v) for k, v in self.obj.items()})
        )


for _name in "mean sum min max count median std var first last".split():
    setattr(Resample, _name, lambda self, op=_name: self.agg(op))

from dataclasses import dataclass
from collections import namedtuple

NamedAgg = namedtuple("NamedAgg", ["column", "aggfunc"])


@dataclass(frozen=True, order=True)
class Interval:
    left: object
    right: object
    closed: str = "right"

    def __post_init__(self):
        if self.left > self.right or self.closed not in (
            "left",
            "right",
            "both",
            "neither",
        ):
            raise ValueError("Invalid interval")

    def __contains__(self, x):
        return (
            self.left < x or self.left == x and self.closed in ("left", "both")
        ) and (x < self.right or x == self.right and self.closed in ("right", "both"))

    @property
    def length(self):
        return self.right - self.left

    @property
    def mid(self):
        return self.left + self.length / 2

    def __str__(self):
        return (
            ("[" if self.closed in ("left", "both") else "(")
            + str(self.left)
            + ", "
            + str(self.right)
            + ("]" if self.closed in ("right", "both") else ")")
        )


class IntervalIndex(Index):
    @classmethod
    def from_breaks(cls, breaks, closed="right", name=None):
        return cls(
            [Interval(a, b, closed) for a, b in zip(breaks, breaks[1:])], name=name
        )

    @classmethod
    def from_arrays(cls, left, right, closed="right", name=None):
        return cls(
            [Interval(a, b, closed) for a, b in zip(left, right, strict=True)],
            name=name,
        )

    @classmethod
    def from_tuples(cls, data, closed="right", name=None):
        return cls([Interval(a, b, closed) for a, b in data], name=name)

    @property
    def left(self):
        return Index([v.left for v in self])

    @property
    def right(self):
        return Index([v.right for v in self])

    @property
    def mid(self):
        return Index([v.mid for v in self])


def interval_range(
    start=0, end=None, periods=None, freq=None, closed="right", name=None
):
    if freq is None and periods is not None and end is not None:
        breaks = np.linspace(start, end, periods + 1)
    else:
        if freq is None:
            freq = 1
        if periods is None:
            periods = int((end - start) // freq)
        breaks = start + freq * np.arange(periods + 1)
    return IntervalIndex.from_breaks(breaks, closed, name)


def cut(
    x,
    bins,
    right=True,
    labels=None,
    retbins=False,
    precision=3,
    include_lowest=False,
    duplicates="raise",
):
    a = Series(x)._float()
    if isinstance(bins, (int, np.integer)):
        if bins < 1:
            raise ValueError("Invalid number of bins")
        lo, hi = np.nanmin(a), np.nanmax(a)
        if lo == hi:
            delta = 0.001 * (abs(lo) or 1)
            edges = np.linspace(lo - delta, hi + delta, bins + 1)
        else:
            edges = np.linspace(lo, hi, bins + 1)
            if right:
                edges[0] -= 0.001 * (hi - lo)
            else:
                edges[-1] += 0.001 * (hi - lo)
    else:
        edges = np.require(bins, dtype=float, requirements=["C", "A"])
    if len(edges) < 2 or np.isnan(edges).any() or np.any(edges[1:] < edges[:-1]):
        raise ValueError("Expected increasing edges")
    if np.any(edges[1:] == edges[:-1]):
        if duplicates != "drop":
            raise ValueError("Duplicate edge")
        edges = np.unique(edges)
    codes = np.empty(len(a), np.int64)
    _call("bins", a, edges, codes, int(right), int(include_lowest))
    if labels is False:
        out = codes if (codes >= 0).all() else np.where(codes < 0, np.nan, codes)
        if isinstance(x, Series):
            out = x._new(out)
    else:
        if labels is None:
            shown = np.round(edges, precision)
            if right and include_lowest:
                shown[0] -= 10 ** (-precision)
            labels = list(
                IntervalIndex.from_breaks(shown, "right" if right else "left")
            )
        if len(labels) != len(edges) - 1:
            raise ValueError("Mismatched labels")
        vals = [np.nan if i < 0 else labels[i] for i in codes]
        out = Categorical(vals, labels, ordered=True)
        if isinstance(x, Series):
            out = Series(out, index=x.index, name=x.name)
    return (out, edges) if retbins else out


def qcut(x, q, labels=None, retbins=False, precision=3, duplicates="raise"):
    edges = np.nanquantile(
        Series(x)._float(), np.linspace(0, 1, q + 1) if isinstance(q, int) else q
    )
    return cut(
        x,
        edges,
        labels=labels,
        include_lowest=True,
        retbins=retbins,
        precision=precision,
        duplicates=duplicates,
    )


def to_timedelta(arg, unit="ns", errors="raise"):
    def one(v):
        if _na(v):
            return np.timedelta64("NaT")
        try:
            if isinstance(v, str):
                if v == "NaT":
                    return np.timedelta64("NaT")
                m = re.fullmatch(
                    r"([-+]?\d+)\s*(days?|hours?|minutes?|seconds?|D|h|m|s|ms|us|ns)", v
                )
                if not m:
                    raise ValueError(v)
                return np.timedelta64(
                    int(m[1]),
                    (
                        "D"
                        if m[2].startswith("day")
                        else m[2][0] if len(m[2]) > 2 else m[2]
                    ),
                )
            return np.timedelta64(int(v), unit)
        except ValueError:
            if errors == "coerce":
                return np.timedelta64("NaT")
            raise

    if np.isscalar(arg):
        return one(arg)
    a = np.array([one(v) for v in arg], dtype="timedelta64[ns]")
    return arg._new(a) if isinstance(arg, Series) else Index(a)


def timedelta_range(start, end=None, periods=None, freq="D", name=None):
    step = to_timedelta(freq if freq[0].isdigit() else "1" + freq)
    lo = to_timedelta(start)
    if periods is None:
        periods = int((to_timedelta(end) - lo) // step) + 1
    return TimedeltaIndex(
        (lo + np.arange(periods) * step).astype("timedelta64[ns]"), name=name
    )


def bdate_range(start, end=None, periods=None, name=None):
    day = to_datetime(start).astype("datetime64[D]")
    if periods is None:
        a = np.arange(day, to_datetime(end).astype("datetime64[D]") + 1)
        a = a[np.is_busday(a)]
    else:
        a = np.busday_offset(day, np.arange(periods), roll="forward")
    return DatetimeIndex(a.astype("datetime64[ns]"), name=name)


def read_fwf(path, colspecs=None, widths=None, names=None):
    text = path.read() if hasattr(path, "read") else Path(path).read_text()
    if widths is not None:
        bounds = np.cumsum([0] + list(widths))
        colspecs = list(zip(bounds, bounds[1:]))
    if colspecs is None:
        raise ValueError("Specify colspecs or widths")
    rows = [[line[a:b].strip() for a, b in colspecs] for line in text.splitlines()]
    if names is None:
        names = rows.pop(0)
    return DataFrame(
        {k: _infer([r[i] or np.nan for r in rows]) for i, k in enumerate(names)}
    )


def read_xml(path):
    from lxml import etree

    def parse(source):
        parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
        if hasattr(source, "read"):
            content = source.read()
            source = io.BytesIO(content.encode() if isinstance(content, str) else content)
        else:
            source = io.BytesIO(Path(source).read_bytes())
        tree = etree.parse(source, parser)
        if tree.docinfo.doctype:
            raise ValueError("DTD is not supported")
        return tree

    rows = [
        {**node.attrib, **{child.tag: child.text for child in node}}
        for node in parse(path).getroot()
    ]
    return DataFrame(
        {
            k: _infer([row.get(k, np.nan) for row in rows])
            for k in dict.fromkeys(k for row in rows for k in row)
        }
    )


def to_pickle(obj, filepath_or_buffer):
    import pickle

    if hasattr(filepath_or_buffer, "write"):
        pickle.dump(obj, filepath_or_buffer)
    else:
        with open(filepath_or_buffer, "wb") as f:
            pickle.dump(obj, f)


def read_pickle(filepath_or_buffer):
    """Only unpickle trusted files. Pickle can run arbitrary code."""
    import pickle

    if hasattr(filepath_or_buffer, "read"):
        return pickle.load(filepath_or_buffer)
    with open(filepath_or_buffer, "rb") as f:
        return pickle.load(f)


def _expression(expr, env):
    # Accept a small set of vector expressions. Calls, attributes, and
    # comprehensions are deliberately outside this grammar.
    import ast

    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.BitAnd: operator.and_,
        ast.BitOr: operator.or_,
        ast.Gt: operator.gt,
        ast.Lt: operator.lt,
        ast.GtE: operator.ge,
        ast.LtE: operator.le,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
    }

    def visit(node):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant) and isinstance(
            node.value, (float, int, str, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp):
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            return {
                ast.USub: operator.neg,
                ast.Not: operator.invert,
                ast.Invert: operator.invert,
            }[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BoolOp):
            from functools import reduce

            return reduce(
                operator.and_ if isinstance(node.op, ast.And) else operator.or_,
                map(visit, node.values),
            )
        if isinstance(node, ast.Compare):
            lhs = visit(node.left)
            result = None
            for op, other in zip(node.ops, node.comparators):
                rhs = visit(other)
                v = binary[type(op)](lhs, rhs)
                result = v if result is None else result & v
                lhs = rhs
            return result
        raise ValueError("Unsupported expression")

    return visit(ast.parse(expr, mode="eval").body)


def eval(expr, local_dict=None):
    return _expression(expr, local_dict or {})


def from_dummies(data, sep=None, default_category=None):
    groups = {}
    for col in data:
        k, v = col.split(sep, 1) if sep else ("", col)
        groups.setdefault(k, []).append((col, v))
    out = {}
    for k, pairs in groups.items():
        labels = []
        for row in zip(*(data[c] for c, _ in pairs)):
            if any(x not in (0, 1) for x in row) or sum(row) > 1:
                raise ValueError("Invalid indicator row")
            if not any(row):
                if default_category is None:
                    raise ValueError("No matching category")
                labels.append(
                    default_category[k]
                    if isinstance(default_category, dict)
                    else default_category
                )
            else:
                labels.append(pairs[row.index(1)][1])
        out[k] = labels
    return DataFrame(out, index=data.index)


def merge_ordered(left, right, on, how="outer", fill_method=None):
    out = merge(left, right, on=on, how=how, sort=True)
    if fill_method is None:
        return out
    if fill_method != "ffill":
        raise ValueError(fill_method)
    return out.ffill()


def lreshape(data, groups, dropna=True):
    ids = [k for k in data if all(k not in cols for cols in groups.values())]
    lengths = {len(cols) for cols in groups.values()}
    if len(lengths) != 1:
        raise ValueError("Expected equally sized groups")
    out = {k: np.tile(data[k].values, next(iter(lengths))) for k in ids}
    for key, cols in groups.items():
        out[key] = np.concatenate([data[c].values for c in cols])
    df = DataFrame(out)
    return df.dropna(subset=list(groups)).reset_index(drop=True) if dropna else df


def wide_to_long(df, stubnames, i, j, sep="", suffix=r"\d+"):
    stubs = _list(stubnames)
    ids = _list(i)
    pieces = {}
    used = set()
    for c in df:
        for stub in stubs:
            m = re.fullmatch(re.escape(stub + sep) + "(" + suffix + ")", str(c))
            if m:
                used.add(c)
                v = m[1]
                pieces.setdefault(int(v) if v.isdigit() else v, {})[stub] = c
    blocks = []
    for v, mapping in pieces.items():
        block = {k: s.values for k, s in df.items() if k not in used}
        block[j] = np.full(len(df), v)
        block.update({k: df[c].values for k, c in mapping.items()})
        blocks.append(DataFrame(block))
    return concat(blocks, ignore_index=True).set_index(ids + [j])


class Timestamp(datetime):
    """Python datetime with ISO string construction, microsecond precision."""

    def __new__(cls, value, *args, **kwargs):
        if isinstance(value, (str, np.datetime64, datetime)):
            d = (
                value
                if isinstance(value, datetime)
                else to_datetime(value).astype("datetime64[us]").item()
            )
            if d is None:
                return NaT
            tz = kwargs.pop("tz", None)
            if tz is not None:
                from zoneinfo import ZoneInfo
                zone = ZoneInfo(tz) if isinstance(tz, str) else tz
                d = d.replace(tzinfo=zone) if d.tzinfo is None else d.astimezone(zone)
            return super().__new__(
                cls,
                d.year,
                d.month,
                d.day,
                d.hour,
                d.minute,
                d.second,
                d.microsecond,
                tzinfo=d.tzinfo,
            )
        return super().__new__(cls, value, *args, **kwargs)

    def to_pydatetime(self):
        return datetime(self.year, self.month, self.day, self.hour, self.minute,
                        self.second, self.microsecond, tzinfo=self.tzinfo, fold=self.fold)

    def to_datetime64(self):
        return np.datetime64(self, "ns")

    def normalize(self):
        return self.replace(hour=0, minute=0, second=0, microsecond=0)

    @property
    def value(self):
        return int(self.to_datetime64().astype(np.int64))


# Closest representable microseconds inside the valid ns timestamp interval.
Timestamp.min = Timestamp(datetime(1677,9,21,0,12,43,145225))
Timestamp.max = Timestamp(datetime(2262,4,11,23,47,16,854775))

from datetime import timedelta


class Timedelta(timedelta):
    def __new__(cls, value=0, *args, **kwargs):
        if isinstance(value, (str, np.timedelta64)):
            delta = to_timedelta(value) if isinstance(value, str) else value
            return super().__new__(
                cls, microseconds=int(delta.astype("timedelta64[us]").astype(int))
            )
        return super().__new__(cls, value, *args, **kwargs)


def _box(x):
    if isinstance(x, np.datetime64):
        return Timestamp(x)
    if isinstance(x, np.timedelta64):
        return NaT if np.isnat(x) else Timedelta(x)
    return x.item() if isinstance(x, np.generic) else x


class DatetimeIndex(Index):
    def _with_freq(self, freq):
        return DatetimeIndex(self.values, name=self.name, freq=freq)

    def __init__(self, data, name=None, freq=None):
        self.freq = freq
        super().__init__(data, dtype="datetime64[ns]", name=name)

    def _new(self, v):
        return DatetimeIndex(v, name=self.name)

    def __sub__(self, other):
        return TimedeltaIndex(self.values - np.asarray(other))

    @property
    def year(self):
        return Index(Series(self.values).dt.year.values)

    @property
    def month(self):
        return Index(Series(self.values).dt.month.values)

    @property
    def day(self):
        return Index(Series(self.values).dt.day.values)

    def to_period(self, freq="D"):
        return PeriodIndex(self.values, freq=freq, name=self.name)


class TimedeltaIndex(Index):
    def __init__(self, data, name=None):
        vals = [to_timedelta(v) if isinstance(v, str) else v for v in data]
        super().__init__(vals, dtype="timedelta64[ns]", name=name)

    def _new(self, v):
        return TimedeltaIndex(v, name=self.name)

    def total_seconds(self):
        return Index(self.values / np.timedelta64(1, "s"))


@dataclass(frozen=True, order=True)
class Period:
    value: object
    freq: str = "D"

    def __post_init__(self):
        unit = {"Y": "Y", "M": "M", "D": "D", "h": "h", "min": "m", "s": "s"}[self.freq]
        object.__setattr__(self, "value", np.datetime64(self.value, unit))

    @property
    def start_time(self):
        return self.value.astype("datetime64[ns]")

    @property
    def end_time(self):
        return (self.value + 1).astype("datetime64[ns]") - np.timedelta64(1, "ns")

    def __str__(self):
        return str(self.value)


class PeriodIndex(Index):
    def __init__(self, data, freq="D", name=None):
        self.freq = freq
        super().__init__(
            [v if isinstance(v, Period) else Period(v, freq) for v in data], name=name
        )

    def _new(self, v):
        return PeriodIndex(v, self.freq, self.name)

    def to_timestamp(self, how="start"):
        return DatetimeIndex(
            [v.start_time if how == "start" else v.end_time for v in self],
            name=self.name,
        )


def period_range(start, end=None, periods=None, freq="D", name=None):
    v = Period(start, freq).value
    if periods is None:
        periods = int(Period(end, freq).value.astype(int) - v.astype(int)) + 1
    return PeriodIndex(v + np.arange(periods), freq, name)


def infer_freq(index):
    a = np.asarray(index)
    if len(a) < 3:
        raise ValueError("Need at least three dates")
    steps = np.diff(a)
    if not np.all(steps == steps[0]):
        return None
    ns = int(steps[0].astype("timedelta64[ns]").astype(int))
    if not ns:
        return None
    for name, value in [
        ("D", 86400000000000),
        ("h", 3600000000000),
        ("min", 60000000000),
        ("s", 1000000000),
        ("ms", 1000000),
        ("us", 1000),
        ("ns", 1),
    ]:
        if ns % value == 0:
            return (str(ns // value) if ns != value else "") + name


class CategoricalIndex(Index):
    def __init__(self, data, categories=None, ordered=False, name=None):
        cat = Categorical(data, categories, ordered)
        self.categories, self.codes, self.ordered = cat.categories, cat.codes, ordered
        super().__init__(cat.values, name=name)


def read_stata(path, columns=None):
    """Read unlabelled Stata 114 records. Delegate other releases to pyreadstat."""
    import struct
    if hasattr(path, "read"):
        blob = path.read()
    else:
        with open(path, "rb") as stream:
            if stream.read(1) != bytes([114]):
                import pyreadstat
                return DataFrame(pyreadstat.read_dta(path, usecols=columns, output_format="dict")[0])
            stream.seek(0)
            blob = stream.read()
    if len(blob) < 109 or blob[0] != 114 or blob[1] not in (1, 2) or blob[2] != 1:
        raise ValueError("Invalid Stata 114 header")
    order = "<" if blob[1] == 2 else ">"
    n, rows = struct.unpack_from(order+"HI",blob,4)
    if not n or n > 32767 or len(blob) < 109 + 199*n + 7:
        raise ValueError("Invalid Stata descriptor length")
    types = blob[109:109+n]
    pos = 109+n
    def strings(width):
        nonlocal pos
        start = pos
        pos += n*width
        return [blob[i:i+width].split(b"\0",1)[0].decode("latin1") for i in range(start,pos,width)]
    names = strings(33)
    if len(set(names)) != n or "" in names:
        raise ValueError("Invalid Stata column names")
    pos += 2*(n+1)
    formats = strings(49)
    labels = strings(33)
    pos += 81*n
    while True:
        if pos+5 > len(blob):
            raise ValueError("Truncated Stata expansion")
        kind, size = struct.unpack_from(order+"BI",blob,pos)
        pos += 5
        if not kind:
            if size:
                raise ValueError("Invalid Stata expansion terminator")
            break
        pos += size
    fields = {251:"i1",252:"i2",253:"i4",254:"f4",255:"f8"}
    limits = {251:101,252:32741,253:2147483621,254:2.**127,255:2.**1023}
    if any(t not in fields and not 1 <= t <= 244 for t in types):
        raise ValueError("Unknown Stata 114 storage type")
    dtype = np.dtype([(name, order+fields[t] if t in fields else f"S{t}") for name,t in zip(names,types)])
    if len(blob)-pos < rows*dtype.itemsize:
        raise ValueError("Truncated Stata records")
    records = np.frombuffer(blob, dtype=dtype, count=rows, offset=pos)
    chosen = names if columns is None else list(columns)
    if len(set(chosen)) != len(chosen) or not set(chosen).issubset(names):
        raise ValueError("Invalid columns")
    data = {}
    indices = {k:i for i,k in enumerate(names)}
    for k in chosen:
        i = indices[k]
        t = types[i]
        if labels[i] or formats[i].startswith(("%t", "%d")):
            raise NotImplementedError("Stata value labels and date formats require conversion")
        if t in fields:
            v = records[k].astype(fields[t])
            missing = v >= limits[t]
            if missing.any():
                if v.dtype.kind == "i":
                    v = v.astype(float)
                v[missing] = np.nan
        else:
            v = np.array([a.split(b"\0",1)[0].decode("latin1") for a in records[k]], object)
        data[k] = v
    return DataFrame(data,index=RangeIndex(rows))


def read_spss(path, usecols=None):
    import pyreadstat

    return DataFrame(
        pyreadstat.read_sav(path, usecols=usecols, output_format="dict")[0]
    )


def read_sas(path, format=None):
    import pyreadstat

    xpt = format == "xport" or format is None and str(path).lower().endswith(".xpt")
    reader = pyreadstat.read_xport if xpt else pyreadstat.read_sas7bdat
    return DataFrame(reader(path, output_format="dict")[0])


def read_html(io, header=None):
    from lxml import html

    doc = html.fromstring(io.read() if hasattr(io, "read") else Path(io).read_bytes())
    dfs = []
    for table in doc.xpath("//table"):
        rows = table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")
        grid = [
            [cell.text_content().strip() for cell in row.xpath("./td|./th")]
            for row in rows
        ]
        if not grid:
            continue
        inferred = 0 if rows[0].xpath("./th") else None
        rowid = inferred if header is None else header
        names = grid[rowid] if rowid is not None else list(range(len(grid[0])))
        if rowid is not None:
            grid = grid[rowid + 1 :]
        dfs.append(
            DataFrame(
                {
                    k: _infer([row[j] or np.nan for row in grid])
                    for j, k in enumerate(names)
                }
            )
        )
    if not dfs:
        raise ValueError("No tables")
    return dfs


class ExcelFile:
    def __init__(self, path):
        import openpyxl

        self.path = path
        self.book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        self.sheet_names = self.book.sheetnames

    def parse(self, sheet_name=0, **kwargs):
        return read_excel(self.path, sheet_name, **kwargs)

    def close(self):
        self.book.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ExcelWriter:
    def __init__(self, path):
        import openpyxl

        self.path = path
        self.book = openpyxl.Workbook()
        self.book.remove(self.book.active)

    def __enter__(self):
        return self

    def __exit__(self, typ, value, tb):
        if typ is None:
            self.close()
        else:
            self.book.close()

    def close(self):
        self.book.save(self.path)
        self.book.close()


def _stata114(df, path):
    import struct

    n = len(df.columns)
    if not n or n > 32767:
        raise ValueError("Unsupported column count")
    names = []
    fields = []
    kinds = []
    formats = []
    for k, s in df.items():
        name = str(k)
        if not re.fullmatch("[A-Za-z_][A-Za-z_0-9]{0,31}", name):
            raise ValueError("Invalid Stata name")
        names.append(name.encode().ljust(33, b"\0"))
        if s.dtype.kind in "fiub":
            if s.dtype.kind in "iu" and any(abs(int(x)) > 2**53 for x in s):
                raise ValueError("Lossy Stata conversion")
            if np.any(np.abs(s.values.astype(float)) >= 2.0**1023):
                raise ValueError("Outside Stata range")
            kinds.append(255)
            fields.append("<d")
            formats.append(b"%10.0g")
        else:
            width = max([1] + [len(str(x).encode("latin1")) for x in s if not _na(x)])
            if width > 244:
                raise ValueError("Stata 114 string width exceeded")
            kinds.append(width)
            fields.append("S" + str(width))
            formats.append(("%" + str(width) + "s").encode())
    header = struct.pack("<BBBBHI", 114, 2, 1, 0, n, len(df)) + bytes(99)
    descriptors = (
        bytes(kinds)
        + b"".join(names)
        + bytes(2 * (n + 1))
        + b"".join(f.ljust(49, b"\0") for f in formats)
        + bytes(114 * n + 5)
    )
    records = np.empty(len(df), dtype=list(zip([str(i) for i in range(n)], fields)))
    for i, (_, s) in enumerate(df.items()):
        records[str(i)] = (
            np.where(_mask(s.values), 2.0**1023, s.values)
            if kinds[i] == 255
            else [b"" if _na(x) else str(x).encode("latin1") for x in s]
        )
    blob = header + descriptors + records.tobytes()
    if hasattr(path, "write"):
        path.write(blob)
    else:
        Path(path).write_bytes(blob)


class HDFStore:
    """HDF5 storage for numeric columns with simple scalar or text labels."""

    def __init__(self, path, mode="a"):
        import h5py

        self.file = h5py.File(path, mode)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.file.close()

    def keys(self):
        return ["/" + k for k in self.file]

    def __getitem__(self, key):
        g = self.file[key]

        def read_array(ds):
            a = ds[()]
            if a.dtype.kind == "S":
                a = np.char.decode(a, "utf8").astype(object)
            return a

        if "block0_values" in g:
            labels = read_array(g["axis0"])
            index = read_array(g["axis1"])
            out = {}
            for name in g:
                if name.startswith("block") and name.endswith("_items"):
                    v = read_array(g[name.replace("_items", "_values")])
                    for j, k in enumerate(read_array(g[name])):
                        out[k] = v[:, j]
            return DataFrame(out, index=index, columns=labels)
        if "values" in g and "index" in g:
            return Series(
                read_array(g["values"]),
                index=read_array(g["index"]),
                name=g.attrs.get("redframe_name"),
            )
        raise ValueError("Unsupported HDF5 layout")

    def put(self, key, value):
        def encode(a):
            if a.dtype.kind in "biuf":
                return a
            if all(isinstance(v, str) for v in a):
                return np.array([s.encode() for s in a], dtype="S")
            raise ValueError("Unsupported HDF dtype")

        if value.values.dtype.kind not in "biuf":
            raise ValueError("Only numeric HDF values supported")
        index = encode(value.index.values)
        if value.ndim == 2:
            columns = encode(value.columns.values)
        if key in self.file:
            del self.file[key]
        g = self.file.create_group(key)

        def attr(obj, k, v):
            obj.attrs[k] = v

        attr(g, "pandas_type", "frame" if value.ndim == 2 else "series")
        attr(g, "pandas_version", "0.15.2")
        attr(g, "encoding", "UTF-8")
        attr(g, "errors", "strict")
        g.attrs["ndim"] = value.ndim

        def add(k, a, label=False):
            ds = g.create_dataset(k, data=a)
            ds.attrs["transposed"] = np.uint8(1)
            if label:
                attr(g, k + "_variety", "regular")
                attr(
                    ds,
                    "kind",
                    {"S": "string", "i": "integer", "u": "integer", "f": "float"}[
                        a.dtype.kind
                    ],
                )
                attr(ds, "name", "N.")

        if value.ndim == 1:
            add("values", value.values)
            add("index", index, True)
            if value.name is not None:
                g.attrs["redframe_name"] = value.name
        else:
            add("axis0", columns, True)
            add("axis1", index, True)
            groups = {}
            for j, (_, s) in enumerate(value.items()):
                groups.setdefault(s.dtype, []).append(j)
            g.attrs["nblocks"] = len(groups)
            for i, indices in enumerate(groups.values()):
                add(f"block{i}_items", columns[indices], True)
                add(
                    f"block{i}_values",
                    np.column_stack([value[value.columns[j]].values for j in indices]),
                )

    __setitem__ = put
    get = __getitem__


def read_hdf(path_or_buf, key=None):
    with HDFStore(path_or_buf, "r") as store:
        if key is None:
            if len(store.keys()) != 1:
                raise ValueError("Supply a key")
            key = store.keys()[0]
        return store[key]


@dataclass
class Flags:
    allows_duplicate_labels: bool = True


class _IndexSlice:
    def __getitem__(self, k):
        return k


IndexSlice = _IndexSlice()


def array(data, dtype=None, copy=True):
    if isinstance(dtype, str) and dtype in _nullable:
        return Series(data, dtype=dtype, copy=copy)
    a = _array(data, dtype)
    return a.copy() if copy else a


@dataclass(frozen=True)
class _NullableDtype:
    name: str
    numpy_dtype: object

    @property
    def kind(self):
        return np.dtype(self.numpy_dtype).kind

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name


def _dtype_class(name, typ):
    class Typed(_NullableDtype):
        def __init__(self):
            super().__init__(name, np.dtype(typ))

    Typed.__name__ = name[0].upper() + name[1:] + "Dtype"
    return Typed


_nullable = {}
for _type in (
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "Float32",
    "Float64",
    "string",
    "boolean",
):
    _dt = _dtype_class(
        _type, {"string": "object", "boolean": "bool"}.get(_type, _type.lower())
    )
    globals()[_dt.__name__] = _dt
    _nullable[_type] = _dt()


def _cast_nullable(v, typ):
    a = _array(v,object) if not isinstance(v,np.ndarray) else _array(v)
    na = _mask(a)
    if typ.kind=="b" and any(v not in (0,1) for v in a[~na]):
        raise TypeError("Expected boolean values")
    if typ.kind in "iu":
        info = np.iinfo(typ.numpy_dtype)
        for x in a[~na]:
            if isinstance(x, (float, np.floating)) and not float(x).is_integer():
                raise ValueError("Non-integer value")
            if not info.min <= int(x) <= info.max:
                raise OverflowError(typ.name)
    if typ.name == "string":
        return _obj([None if _na(x) else str(x) for x in a])
    if not na.any():
        return a.astype(typ.numpy_dtype)
    if typ.kind == "f":
        out = np.full(len(a), np.nan, dtype=typ.numpy_dtype)
    else:
        out = np.full(len(a), None, dtype=object)
    out[~na] = a[~na].astype(typ.numpy_dtype)
    return out


@dataclass(frozen=True)
class CategoricalDtype:
    categories: object = None
    ordered: bool = False


def _convert(s):
    v = s.values
    ok = v[~_mask(v)]
    if not len(ok):
        return s.copy()
    if all(isinstance(x, (bool, np.bool_)) for x in ok):
        dtype = "boolean"
    elif all(isinstance(x, str) for x in ok):
        dtype = "string"
    elif all(isinstance(x, (float, int, np.integer, np.floating)) for x in ok):
        dtype = "Int64" if all(float(x).is_integer() for x in ok) else "Float64"
    else:
        return s.copy()
    return s.astype(dtype)


# Optional interoperability adapters. Nothing opens a display, network
# connection or external account during import or benchmarking.
def _clipboard(text=None):
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    try:
        if text is None:
            return root.clipboard_get()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
    finally:
        root.destroy()


def read_clipboard(sep="\t", **kwargs):
    return read_csv(io.StringIO(_clipboard()), sep=sep, **kwargs)


def read_gbq(query, project_id=None, *, client=None):
    if client is None:
        from google.cloud import bigquery

        client = bigquery.Client(project=project_id)
    rows = client.query(query).result()
    return DataFrame([dict(row.items()) for row in rows])


class _StructAccessor:
    def __init__(self, s):
        self.s = s
        if not all(_na(x) or isinstance(x, dict) for x in s):
            raise AttributeError("Expected dictionaries")

    def field(self, key):
        return self.s.map(lambda d: None if _na(d) else d.get(key)).rename(key)

    def explode(self):
        return DataFrame([{} if _na(d) else d for d in self.s], index=self.s.index)


class _ListAccessor:
    def __init__(self, s):
        self.s = s
        if not all(_na(x) or isinstance(x, (list, np.ndarray, tuple)) for x in s):
            raise AttributeError("Expected list values")

    def len(self):
        return self.s.map(lambda v: np.nan if _na(v) else len(v))

    def __getitem__(self, k):
        return self.s.map(lambda v: None if _na(v) else v[k])

    def flatten(self):
        return Series(
            [item for v in self.s if not _na(v) for item in v], name=self.s.name
        )


class _Sparse:
    def __init__(self, obj):
        self.obj = obj

    @property
    def density(self):
        return (
            np.count_nonzero(self.obj.values) / self.obj.size if self.obj.size else 0.0
        )

    def to_coo(self):
        from scipy.sparse import coo_matrix

        if self.obj.ndim == 2:
            return coo_matrix(self.obj.values)
        if not isinstance(self.obj.index, MultiIndex) or self.obj.index.nlevels != 2:
            raise ValueError("Expected 2-level index")
        x, rows = factorize(self.obj.index.get_level_values(0))
        y, cols = factorize(self.obj.index.get_level_values(1))
        return (
            coo_matrix((self.obj.values, (x, y)), shape=(len(rows), len(cols))),
            list(rows),
            list(cols),
        )

    def to_dense(self):
        return self.obj.copy()


class _Style:
    def __init__(self, obj):
        self.obj = obj
        self.formatters = {}
        self.caption = None
        self.highlight = None

    def format(self, formatter):
        self.formatters = (
            formatter
            if isinstance(formatter, dict)
            else dict.fromkeys(self.obj, formatter)
        )
        return self

    def set_caption(self, text):
        self.caption = text
        return self

    def highlight_max(self, color="yellow"):
        if not re.fullmatch(r"[a-zA-Z0-9#]+", color):
            raise ValueError("Invalid color")
        self.highlight = color
        return self

    def to_html(self):
        from html import escape

        caption = (
            "<caption>" + escape(str(self.caption)) + "</caption>"
            if self.caption
            else ""
        )
        title = (
            "<tr><th></th>"
            + "".join("<th>" + escape(str(k)) + "</th>" for k in self.obj)
            + "</tr>"
        )
        maxima = {k: s.max() for k, s in self.obj.items()} if self.highlight else {}
        rows = []
        for i, row in zip(self.obj.index, self.obj.itertuples(False, None)):
            cells = ["<th>" + escape(str(i)) + "</th>"]
            for k, v in zip(self.obj, row):
                f = self.formatters.get(k, str)
                text = f(v) if callable(f) else f.format(v)
                style = (
                    f' style="background-color:{self.highlight}"'
                    if self.highlight and v == maxima[k]
                    else ""
                )
                cells.append("<td" + style + ">" + escape(str(text)) + "</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        return (
            "<table>"
            + caption
            + "<thead>"
            + title
            + "</thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )


class DateOffset:
    def __init__(self, n=1, **kw):
        self.n = n
        self.kwds = kw

    def __radd__(self, value):
        from dateutil.relativedelta import relativedelta

        return Timestamp(
            Timestamp(value) + self.n * relativedelta(**(self.kwds or {"days": 1}))
        )

    def __rsub__(self, value):
        return DateOffset(-self.n, **self.kwds).__radd__(value)


@dataclass(frozen=True)
class Grouper:
    key: object = None
    freq: object = None
    level: object = None


def show_versions():
    import sys, platform

    print("RedFrame 0.5.0", platform.platform(), sys.version, "NumPy", np.__version__)


from contextlib import contextmanager
from contextvars import ContextVar

_DEFAULTS = {
    "mode.use_inf_as_na": False,
    "display.max_rows": 60,
    "display.max_columns": 20,
    "display.precision": 6,
    "display.float_format": None,
}
_SETTINGS = ContextVar("rf_options", default=_DEFAULTS)


def get_option(key):
    if key == "use_inf_as_na":
        key = "mode.use_inf_as_na"
    return _SETTINGS.get()[key]


def set_option(key, value, *, _stacklevel=2):
    if key in ("use_inf_as_na", "mode.use_inf_as_na"):
        import warnings
        warnings.warn("use_inf_as_na option is deprecated", FutureWarning, stacklevel=_stacklevel)
        key = "mode.use_inf_as_na"
    if key not in _DEFAULTS:
        raise KeyError(key)
    _SETTINGS.set({**_SETTINGS.get(), key: value})


def reset_option(key):
    if key == "use_inf_as_na": key = "mode.use_inf_as_na"
    if key == "all":
        _SETTINGS.set(_DEFAULTS)
    else:
        set_option(key, _DEFAULTS[key])


def describe_option(key=""):
    for k, v in _DEFAULTS.items():
        if key in k:
            print(k, "default", v, "current", get_option(k))


@contextmanager
def option_context(*args):
    if len(args) % 2:
        raise ValueError("Expected pairs")
    token = _SETTINGS.set(_SETTINGS.get())
    try:
        for i in range(0, len(args), 2):
            set_option(args[i], args[i + 1], _stacklevel=4)
        yield
    finally:
        _SETTINGS.reset(token)


def set_eng_float_format(accuracy=3):
    from matplotlib.ticker import EngFormatter

    set_option("display.float_format", EngFormatter(places=accuracy))
