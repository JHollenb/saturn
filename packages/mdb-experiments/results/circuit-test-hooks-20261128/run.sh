#!/usr/bin/env bash
# mrun payload entry: circuit test, counting hooks foreign vs own, on GPU. env HK_MODELS HK_CTX HK_REPEATS
set -uo pipefail
export PYTHONPATH="$PWD/src:$PWD/packages/mdb/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/data/c/cache/gpuhost/huggingface TMPDIR=/data/c/cache/gpuhost/mdb-interop/tmp WANDB_DISABLED=true
export HK_OUT="$PWD/out/result.json"
echo "== revision $(cat REVISION 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
timeout 900 python hooks_gpu.py
RC=$?
echo "SCRIPT_RC $RC"
echo "RESULT_JSON_BEGIN"; cat "$HK_OUT" 2>/dev/null; echo; echo "RESULT_JSON_END"
exit $RC
