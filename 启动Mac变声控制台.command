#!/bin/zsh
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export OMP_NUM_THREADS=4

MPS_PY="/Users/eranthe/Documents/audio/local-vc-bench/seed-vc/.venv/bin/python"
if [ -x "$MPS_PY" ]; then
  PY_BIN="$MPS_PY"
else
  PY_BIN="./.venv/bin/python"
fi

echo "启动 Voice Dock (Mac Applio RVC v2 MPS 全模型版) -> http://127.0.0.1:8080 ..."
(sleep 1.8 && open "http://127.0.0.1:8080") &
exec "$PY_BIN" -m edge.server --host 127.0.0.1 --port 8080
