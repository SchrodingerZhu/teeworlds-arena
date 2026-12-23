#!/usr/bin/env bash
# Builds the training library. Usage: build.sh <repository> <output folder>
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
library=$(dirname "$ARENA_SOLOFNG_LIBRARY")
unset NIX_ENFORCE_NO_NATIVE # the library runs only on the machine that builds it
g++ -std=c++20 -O3 -march=native -ffast-math -fno-finite-math-only -Wall -shared -fPIC -I"$1/native" "$here/rollout.cpp" \
	-L"$library" -larena-solofng -Wl,-rpath,"$library" -o "$2/librollout.so"
