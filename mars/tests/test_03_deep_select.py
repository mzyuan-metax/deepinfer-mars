#!/usr/bin/env python
"""DeepSelect-Mars verification on Mars GPU (real machine).

Checks:
  1. correctness vs torch.topk (values descending + indices; distinct-value
     tie semantics documented) across shapes incl. M not multiple of blk_m.
  2. edge cases: k=N, small N, k=1.
  3. fallback path (bf16 input -> torch.topk, semantics preserved).
  4. perf: TileLang topk vs torch.topk (honest comparison, CUDA events).

Run (real machine):
  export HPCC_PATH=/opt/hpcc; export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
  export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
  PYTHONPATH=/home/test/tilelang-src:<pkg_parent> CUDA_VISIBLE_DEVICES=1 \
    flock -w 600 /home/test/.gpu-test.lock \
    ~/fa-venv/bin/python test_deep_select_mars.py
"""
import sys

import torch

from deep_select_mars import topk, backend_info

torch.manual_seed(0)
DEV = "cuda"
print("backend_info:", backend_info())

fails = []


def check_values_indices(name, got_v, got_i, ref_v, ref_i):
    # values: descending, must match torch.topk values exactly (float32 rand)
    if not torch.allclose(got_v.float(), ref_v.float(), rtol=1e-5, atol=1e-6):
        fails.append(f"{name}: values mismatch maxdiff={(got_v.float()-ref_v.float()).abs().max().item():.2e}")
        print(f"  [FAIL] {name}: values")
        return
    # indices: compare as sorted index sets per row (tie order may differ)
    gi, _ = torch.sort(got_i.long(), dim=1)
    ri, _ = torch.sort(ref_i.long(), dim=1)
    # distinct-value semantics: for duplicate maxima torch returns all copies,
    # ours collapses — only compare set equality when ref values are distinct
    dup_rows = (ref_v[:, 1:] == ref_v[:, :-1]).any(dim=1)
    if dup_rows.any():
        rows_ok = (~dup_rows)
        if not torch.equal(gi[rows_ok], ri[rows_ok]):
            fails.append(f"{name}: indices mismatch (distinct rows)")
            print(f"  [FAIL] {name}: indices")
            return
        n_dup = int(dup_rows.sum())
        print(f"  [ok] {name}: values OK, indices OK ({n_dup} dup-value rows skipped per tie semantics)")
    else:
        if not torch.equal(gi, ri):
            fails.append(f"{name}: indices mismatch")
            print(f"  [FAIL] {name}: indices")
            return
        print(f"  [ok] {name}: values + indices exact")


print("\n=== 1. correctness vs torch.topk ===")
for (M, N, K) in [(320, 128, 6), (64, 512, 32), (128, 1024, 8), (100, 256, 16), (7, 33, 5)]:
    x = torch.rand(M, N, device=DEV, dtype=torch.float32)
    v, i = topk(x, K)
    rv, ri = torch.topk(x, K, dim=-1)
    check_values_indices(f"M{M}_N{N}_K{K}", v, i, rv, ri)

print("\n=== 2. edge cases ===")
x = torch.rand(64, 8, device=DEV, dtype=torch.float32)
v, i = topk(x, 8)  # k = N
rv, ri = torch.topk(x, 8, dim=-1)
check_values_indices("k=N(8/8)", v, i, rv, ri)

v, i = topk(x, 1)  # k = 1
rv, ri = torch.topk(x, 1, dim=-1)
check_values_indices("k=1", v, i, rv, ri)

x3 = torch.rand(1, 2048, device=DEV, dtype=torch.float32)
v, i = topk(x3, 512)  # DSA-indexer-like shape
rv, ri = torch.topk(x3, 512, dim=-1)
check_values_indices("indexer-shape(1,2048,k512)", v, i, rv, ri)

print("\n=== 3. fallback path (bf16 -> torch.topk) ===")
xb = torch.rand(64, 128, device=DEV, dtype=torch.bfloat16)
v, i = topk(xb, 6)
rv, ri = torch.topk(xb, 6, dim=-1)
# fallback follows DeepSelect sorted=False semantics (set-correct, order not
# guaranteed) -> compare as multisets (sort both), not elementwise order
ok = torch.allclose(v.float().sort(dim=1).values, rv.float().sort(dim=1).values, rtol=1e-2) and torch.equal(
    torch.sort(i.long(), dim=1).values, torch.sort(ri.long(), dim=1).values)
print(f"  bf16 fallback: {'OK' if ok else 'FAIL'} (dtype out: {v.dtype}, idx out: {i.dtype})")
if not ok:
    fails.append("bf16 fallback mismatch")

# indices_type=int32 path
v, i = topk(torch.rand(64, 128, device=DEV, dtype=torch.float32), 6, indices_type=torch.int32)
print(f"  indices_type=int32: {'OK' if i.dtype == torch.int32 else 'FAIL'}")

# return_value=False
v, i = topk(torch.rand(64, 128, device=DEV, dtype=torch.float32), 6, return_value=False)
print(f"  return_value=False: {'OK' if v is None else 'FAIL'}")

print("\n=== 4. perf: TileLang topk vs torch.topk (median of 50) ===")


def bench(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return ts[len(ts) // 2]


for (M, N, K, tag) in [(320, 128, 6, "MoE-gate-like"), (64, 512, 32, "mid"),
                       (1, 2048, 512, "DSA-indexer-like"), (256, 4096, 64, "large-N")]:
    x = torch.rand(M, N, device=DEV, dtype=torch.float32)
    t_tl = bench(lambda: topk(x, K))
    t_tc = bench(lambda: torch.topk(x, K, dim=-1))
    print(f"  {tag:20s} M{M} N{N} k{K}: tilelang={t_tl*1e3:8.1f}us torch={t_tc*1e3:8.1f}us "
          f"ratio={t_tc/max(t_tl,1e-9):5.2f}x")

print("\n=== summary ===")
if fails:
    print(f"FAIL ({len(fails)}):")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("DEEP_SELECT_MARS_PASS")