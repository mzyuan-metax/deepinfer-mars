#!/usr/bin/env bash
# deepinfer-mars 功能测试闭环（一键）
# 前提：HPCC SDK 在 $HPCC_PATH（默认 /opt/hpcc）；tilelang-mars 可导入；空闲 GPU。
# 用法：CUDA_VISIBLE_DEVICES=<card> bash mars/tests/run_all.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY="${PYTHON:-python3}"
[ -f "$HPCC_PATH/ompi/lib/libmpi.so.40" ] || { echo "FATAL: libmpi.so.40 missing (HPCC_PATH=$HPCC_PATH)"; exit 2; }
pass=0; fail=0
for t in test_01_imports test_02_compile test_03_deep_select; do
    echo "=== $t ==="
    if "$PY" "$HERE/$t.py"; then pass=$((pass+1)); else fail=$((fail+1)); echo "!!! $t FAILED"; fi
done
echo "=== summary: $pass passed / $fail failed ==="
[ "$fail" -eq 0 ] || exit 1
