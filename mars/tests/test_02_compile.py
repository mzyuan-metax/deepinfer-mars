#!/usr/bin/env python
"""test_02: compile-verify all 53 jit entries of the 34 ported kernel modules
on the tilelang-mars hpcc backend (real machine, htcc).

Reproduces the 53/53 result: generic annotation/name heuristics for synthesized
compile-time args + REAL_ARGS overrides where the upstream kernels impose
strict compile-time contracts (documented in AGENTS.md §5.2).

Requires: tilelang-mars with the HPCC PDL-launcher fix (native launch for
pdl_sync_map kernels); see mars/docs/PORT-DIFF.md §4.

Exit 0 = all entries compiled; 1 = any failure (listed).
"""
import importlib
import inspect
import os
import sys
import typing

import torch

import tilelang_ops.cache_common as CC

HERE = os.path.dirname(os.path.abspath(__file__))
CUDA_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "tilelang_ops", "cuda"))
SKIP = {"__init__.py", "conftest.py"}

# Real compile-time args (verified against upstream dispatch-layer call sites).
# dict -> kwargs; tuple -> positional args.
REAL_ARGS = {
    ("kv_index_cat", "kv_index_cat_tl"):
        (("int32", 128, 512, 640), {}),
    ("prepare_cp_mirror", "prepare_cp_mirror_tl"):
        ((), {"cp_size": 2, "compress_ratios": (2, 2), "layout_compress_ratio": 2}),
    ("prepare_decode_metadata", "prepare_v4_decode_metadata_tl"):
        ((), {"max_seqlen_q": 8192, "max_num_blocks": 1024, "window_size": 128,
              "swa_block_size": 64, "block_size": 64, "force_load_balance": False,
              "ca_ratios": (2,), "dense_ratios": (2,), "sparse_ratios": ()}),
    ("dflash", "confidence_head_fused_tl"):
        ((), {"n_embed": 5120, "markov_rank": 0, "has_markov_emb": False}),
    ("fused_transform", "fused_norm_rope_cast_store_kvcache_tl"):
        ((), {"num_heads": 1, "head_dim": 512, "do_norm": True, "norm_eps": 1e-6,
              "do_rope": True, "rotary_dim": 64, "rope_offset": 448,
              "positions_dtype": "int32", "is_neox": True, "conjugate": False,
              "cast_fmt": "e4m3", "num_per_channels": 32, "round_sf": True,
              "sf_format": "ue8m0", "return_quant": True, "return_bf16": False,
              "bf16_stage": "norm", "cache_layout": CC.V41_FORMAT,
              "block_size": 64, "small_batch": False}),
    ("gather", "gather_tl"):
        ((), {"D": 128, "dtype": torch.float32, "index_dtype": torch.int32,
              "x_stride": 128}),
}


def int_guess(name):
    n = name.lower()
    if "vocab" in n:
        return 129280
    if any(k in n for k in ("dim", "head", "width", "hidden", "embed", "model_len", "seqlen")):
        return 512
    if "topk" in n or "top_k" in n:
        return 512
    if any(k in n for k in ("ratio", "rank")):
        return 2
    if "block" in n:
        return 64
    if any(k in n for k in ("num_layers", "layers")):
        return 40
    if any(k in n for k in ("num_experts", "experts", "physical")):
        return 384
    if any(k in n for k in ("steps", "chunks")):
        return 4
    if "num" in n or "count" in n:
        return 8
    return 128


def build_args(fn):
    sig = inspect.signature(fn)
    kwargs = {}
    for pname, p in sig.parameters.items():
        if pname in ("self", "cls") or p.default is not inspect.Parameter.empty:
            continue
        ann = p.annotation
        ann_name = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
        try:
            if not isinstance(ann, str) and ann is CC.KVCacheFormat:
                kwargs[pname] = CC.V41_FORMAT
                continue
            if "KVCacheFormat" in ann_name:
                kwargs[pname] = CC.V41_FORMAT
                continue
            if not isinstance(ann, str) and ann is torch.dtype:
                kwargs[pname] = torch.float32
                continue
            origin = typing.get_origin(ann) if not isinstance(ann, str) else None
            if origin is typing.Literal:
                a = typing.get_args(ann)
                if a:
                    kwargs[pname] = a[0]
                    continue
            if ann is bool or ann_name == "bool":
                kwargs[pname] = False
                continue
            if ann is int or ann_name == "int":
                kwargs[pname] = int_guess(pname)
                continue
            if ann is str or ann_name == "str":
                kwargs[pname] = "both"
                continue
        except Exception:
            pass
        kwargs[pname] = 128
    return kwargs


def is_jit_impl(obj):
    t = type(obj)
    return getattr(t, "__module__", "") == "tilelang.jit" or t.__name__ == "JITImpl"


total = compiled = 0
fails = []
for fn in sorted(os.listdir(CUDA_DIR)):
    if not fn.endswith(".py") or fn in SKIP:
        continue
    mod_name = fn[:-3]
    try:
        mod = importlib.import_module(f"tilelang_ops.cuda.{mod_name}")
    except Exception as e:
        fails.append((mod_name, "-", f"IMPORT {type(e).__name__}: {str(e)[:80]}"))
        continue
    for ename, eobj in [(n, o) for n, o in vars(mod).items()
                        if not n.startswith("_") and is_jit_impl(o)]:
        total += 1
        try:
            if (mod_name, ename) in REAL_ARGS:
                args, kwargs = REAL_ARGS[(mod_name, ename)]
                eobj(*args, **kwargs)
            else:
                orig = getattr(eobj, "func", eobj)
                eobj(**build_args(orig))
            compiled += 1
        except Exception as e:
            fails.append((mod_name, ename, f"{type(e).__name__}: {str(e)[:90]}"))

print(f"compile: {compiled}/{total} jit entries OK")
for m, e, msg in fails:
    print(f"  FAIL {m}.{e}: {msg}")
sys.exit(1 if fails else 0)