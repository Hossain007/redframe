"""Inventory of names and signature gaps. Does not infer behavioral coverage."""

import inspect, json
from pathlib import Path
import pandas as pd, redframe as rf


def names(obj):
    return {k for k in dir(obj) if not k.startswith("_")}


def parameters(obj, name):
    try:
        method = inspect.getattr_static(obj, name)
        if isinstance(method, (staticmethod, classmethod)):
            method = method.__func__
        if not callable(method):
            return None
        return [
            k
            for k, v in inspect.signature(method).parameters.items()
            if not k.startswith("_")
            and k not in ["self", "cls"]
            and v.kind not in (v.VAR_POSITIONAL, v.VAR_KEYWORD)
        ]
    except (ValueError, TypeError, AttributeError):
        return None


summary = {}
for label, ref, impl in [
    ("module", pd, rf),
    ("DataFrame", pd.DataFrame, rf.DataFrame({})),
    ("Series", pd.Series, rf.Series([])),
    ("Index", pd.Index, rf.Index([])),
    ("MultiIndex", pd.MultiIndex, rf.MultiIndex.from_tuples([], names=["a", "b"])),
]:
    public = names(ref)
    missing = sorted(public - names(impl))
    gaps = {}
    for k in sorted(public & names(impl)):
        expected = parameters(ref, k)
        actual = parameters(impl, k)
        if expected is not None and actual is not None:
            absent = [kw for kw in expected if kw not in actual]
            if absent:
                gaps[k] = absent
    summary[label] = dict(
        reference_names=len(public),
        present_names=len(public) - len(missing),
        missing=missing,
        missing_explicit_parameters=gaps,
    )
    print(
        label,
        len(public) - len(missing),
        "of",
        len(public),
        "names present,",
        len(gaps),
        "signatures missing explicit names",
    )
Path("api-audit.json").write_text(json.dumps(summary, indent=2))
