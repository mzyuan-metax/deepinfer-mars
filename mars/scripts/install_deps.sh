#!/usr/bin/env bash
# 离线感知依赖安装（真机 wheelhouse 形态）
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"
WHEELHOUSE="${WHEELHOUSE:-}"
if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
    echo "WHEELHOUSE 未设置——尝试在线安装（离线机请设置 WHEELHOUSE=<wheelhouse 路径>）"
    pip install -r "$REQ"
fi
echo "deps OK (tilelang-mars / torch / apache-tvm-ffi 按 ENV.md 口径单独 provision)"
