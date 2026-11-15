#!/usr/bin/env bash
O=/data/c/cache/gpuhost/showcase/d
mkdir -p $O
BUDGET=300 bash run.sh exp4_brackets.py $O
BUDGET=240 bash run.sh exp5_neurons.py $O
