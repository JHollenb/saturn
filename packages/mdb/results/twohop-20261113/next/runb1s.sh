#!/usr/bin/env bash
set -uo pipefail
export PYTHONPATH="$PWD/src:$PWD/packages/mdb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
echo "== revision $(cat REVISION)"
/usr/bin/time -v timeout 580 python b1_score.py /data/a/llm-models/Qwen3-1.7B-Base /data/c/cache/gpuhost/twohop-run1 /data/c/cache/gpuhost/twohop-b1 b1-score.json 2> time.err
echo "DRIVER_RC $?"
grep -E "Maximum resident|Elapsed" time.err; grep -A6 Traceback time.err | tail -8; true
