#!/usr/bin/env bash
O=/data/c/cache/gpuhost/showcase/f
mkdir -p $O
BUDGET=560 bash run.sh exp6_tlnull.py "$@" $O
