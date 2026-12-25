#!/bin/sh
set -eu
. ./compiler.sh
blood build redframe --release --emit cdylib --emit-header rf.h -o librf.so
gcc -O3 -fPIC -shared -pthread -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
    -I"$(python -c 'import numpy;print(numpy.get_include())')" bridge.c -L. -lrf -Wl,-rpath,'$ORIGIN' -o _rfbridge.so
