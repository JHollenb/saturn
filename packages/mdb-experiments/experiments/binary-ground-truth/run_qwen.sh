#!/usr/bin/env bash
# mrun wrapper for qwen_backtest.py (payload: src + packages/mdb/src + this dir + r1_items.json)
set -uo pipefail
S=/data/c/cache/gpuhost/mdb-interop
export PYTHONPATH="$PWD/src:$PWD/packages/mdb/src:$PWD:$S/site-libs2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/data/c/cache/gpuhost/huggingface TMPDIR=$S/tmp
OUT=/data/c/cache/gpuhost/binlessons/$(cat REVISION)
mkdir -p $OUT
echo "== revision $(cat REVISION)"
timeout 540 python qwen_backtest.py /data/a/llm-models/Qwen3-1.7B-Base r1_items.json $OUT 8
echo "DRIVER_RC $? OUT $OUT"
