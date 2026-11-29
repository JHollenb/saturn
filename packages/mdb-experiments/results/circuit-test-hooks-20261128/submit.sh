#!/usr/bin/env bash
# usage: submit.sh LABEL MODELS CTXS REPEATS VRAM_MB   (priority 70, pinned to gpuhost; streams the log)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(git -C "$HERE" rev-parse --show-toplevel)"
export MRUN_URL=${MRUN_URL:-http://127.0.0.1:19025}
S="$(mktemp -d /tmp/hk-gpu.XXXXXX)"; trap 'rm -rf "$S"' EXIT
mkdir -p "$S/packages/mdb"
cp "$HERE/hooks_gpu.py" "$HERE/run.sh" "$S/"
rsync -a --exclude __pycache__ --exclude static "$ROOT/packages/mdb/src" "$S/packages/mdb/"
rsync -a --exclude __pycache__ "$ROOT/src" "$S/"
{ git -C "$ROOT" rev-parse HEAD; git -C "$ROOT" status --porcelain -- src packages/mdb/src | sed 's/^/dirty: /'; } > "$S/REVISION"
cd "$S"
~/domains/common/bin/mrun submit -e "mdb-circuit-hooks-$1" --payload . --pin gpuhost --gpu --vram "$5" --ram 8000 \
  --priority 70 --timeout 960 --env-alias mrun -- env HK_MODELS="$2" HK_CTX="$3" HK_REPEATS="$4" bash run.sh
