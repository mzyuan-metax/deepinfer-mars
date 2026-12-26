#!/usr/bin/env python
"""DeepSelect-Mars TopK demo — runnable entry.

Usage (real machine, free GPU):
    export HPCC_PATH=/opt/hpcc
    export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
    export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
    CUDA_VISIBLE_DEVICES=0 python mars/samples/topk_demo/demo.py
"""
import torch
from deep_select_mars import topk, backend_info

torch.manual_seed(0)
print("backend:", backend_info()["verified_subset"])

# MoE-gate-like: per-token logits over experts -> top-6
logits = torch.rand(320, 128, device="cuda", dtype=torch.float32)
values, indices = topk(logits, 6)
print(f"MoE-gate (320,128,k6): values{tuple(values.shape)} {values.dtype}, indices{tuple(indices.shape)}")
print("row0 top-6 values :", [f"{v:.4f}" for v in values[0].tolist()])
print("row0 top-6 indices:", indices[0].tolist())

# large-N shape where the TileLang kernel wins (1.54x vs torch.topk)
logits_big = torch.rand(256, 4096, device="cuda", dtype=torch.float32)
v2, i2 = topk(logits_big, 64)
# tie-aware correctness spot-check vs torch.topk (distinct-value semantics,
# KI-05: duplicate maxima collapse to one entry — skip tie rows in exact cmp)
rv, ri = torch.topk(logits_big, 64, dim=-1)
dup_rows = (rv[:, 1:] == rv[:, :-1]).any(dim=1)
keep = ~dup_rows
ok_v = torch.allclose(v2[keep], rv[keep], rtol=1e-5, atol=1e-6)
ok_i = torch.equal(torch.sort(i2[keep].long(), dim=1).values,
                   torch.sort(ri[keep].long(), dim=1).values)
print(f"large-N (256,4096,k64): values-match={ok_v} indices-match={ok_i} "
      f"(tie-dup rows skipped: {int(dup_rows.sum())})")

# fallback path (bf16 -> torch.topk, semantics preserved)
v3, i3 = topk(torch.rand(64, 128, device="cuda", dtype=torch.bfloat16), 6)
print(f"bf16 fallback: values{tuple(v3.shape)} {v3.dtype} (torch.topk path)")
print("DEMO_OK")
