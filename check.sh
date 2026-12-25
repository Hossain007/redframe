#!/bin/sh
set -eu
. ./compiler.sh
export MPLBACKEND=Agg
blood check
blood test
sh build.sh
python isolated.py
python verify.py
python extended.py
python analytics_test.py
python index_test.py
python options_test.py
python edge_test.py
python labels_test.py
python grouped_test.py
python temporal_test.py
python duplicate_columns_test.py
python optimization_test.py
python performance_regression_test.py
REDFRAME_THREADS=4 python worker_test.py
python integration.py
if python -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(n) is None for n in ['tables','h5py']))"; then
    python hdf_test.py
else
    echo "SKIPPED HDF cross-read requires tables and h5py"
fi
python audit.py
python upstream.py "${1:-reference}"
python join_test.py
REDFRAME_THREADS=4 python join_test.py
REDFRAME_THREADS=4 python sort_worker_test.py
REDFRAME_THREADS=8 python parallel_parity.py
REDFRAME_THREADS=1 python compact_test.py
REDFRAME_THREADS=8 python compact_test.py
REDFRAME_THREADS=1 python native_test.py
REDFRAME_THREADS=8 python native_test.py
