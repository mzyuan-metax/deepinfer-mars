#!/usr/bin/env python
"""test_01: 34/34 kernel modules import in package context (decoration-level
compatibility on tilelang-mars hpcc). Relative imports (..common/..cache_common/
.random_sampling/.quant) resolve via the tilelang_ops package layout."""
import importlib
import os
import sys

CUDA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "tilelang_ops", "cuda")
CUDA_DIR = os.path.normpath(CUDA_DIR)
SKIP = {"__init__.py", "conftest.py"}
ok, fail = [], []
for fn in sorted(os.listdir(CUDA_DIR)):
    if not fn.endswith(".py") or fn in SKIP:
        continue
    mod = f"tilelang_ops.cuda.{fn[:-3]}"
    try:
        importlib.import_module(mod)
        ok.append(fn[:-3])
    except Exception as e:
        fail.append((fn[:-3], f"{type(e).__name__}: {str(e)[:90]}"))
print(f"imports: {len(ok)}/{len(ok)+len(fail)} OK")
for m, msg in fail:
    print(f"  FAIL {m}: {msg}")
sys.exit(1 if fail else 0)
