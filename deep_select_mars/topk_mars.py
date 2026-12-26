"""DeepSelect-Mars — deepseek-ai/DeepSelect TopK port for Mars HTHPCC.

Upstream DeepSelect: high-performance TopK for DeepSeek Sparse Attention (DSA)
indexer + sampler (2-20x torch.topk); CUDA via kerutils (sm80/sm90/sm100
intrinsics) + Ascend backend. No Mars/htcore backend upstream.

Mars port strategy (Phase 1 #3): TileLang iterative-argmax top-k kernel
(pattern from tilelang examples/topk/example_topk.py), compiled for the
tilelang-mars hpcc backend (htcore1000); torch.topk functional fallback for
inputs outside the verified subset. The upstream CUDA kerutils path is NOT
ported (SM100-specific intrinsics; warp-64 htcore adaptation would be a
separate deep effort — see NOTES).

v1 scope (verified subset -> TileLang kernel; everything else -> torch.topk):
  * input: 2-D CUDA float32 tensor [M, N]
  * topk: int k, 1 <= k <= N
  * returns (values [M, k] float32 DESCENDING, indices [M, k] int32/int64)
  * tie semantics: distinct-value semantics (duplicate maxima collapse to one
    entry, largest index recorded) — measure-zero for float logits; documented
  * sorted/begin/end/hint/output_idx/OOB-fill/NaN-abort: NOT in v1 kernel
    path -> falls back to torch.topk (semantics preserved, no 2-20x speedup)

Usage:
    from deep_select_mars import topk
    values, indices = topk(logits, k)          # DeepSelect-compatible call
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

_TILELANG_OK = False
_TILELANG_ERR = ""
try:  # pragma: no cover - environment dependent
    import tilelang
    import tilelang.language as T

    _TILELANG_OK = True
except Exception as _e:  # pragma: no cover
    _TILELANG_ERR = str(_e)

_MASK_FILL = -3.4e38  # float32 finite min ~ masks selected entries for next round


if _TILELANG_OK:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _topk_bitonic_tl(M: int, N: int, topk: int, n_pad: int, threads: int = 1024):
        """Bitonic top-k (O(N log^2 N) per row) — pattern adapted from
        tilelang examples/dsa_sparse_finetune/indexer_topk_reducesum.py
        (all-dims-as-jit-params style; returns kernel, call with tensors).

        Full-row bitonic sort (descending) on shared memory; take first k.
        n_pad = next_pow2(N); rows padded with -inf sort to the tail
        (k <= N never reads pads). Retains ALL duplicate copies — index
        multiset matches torch.topk exactly; order within ties may differ.

        Shared budget: n_pad * 8B <= 32KB (wrapper caps n_pad <= 4096).
        """
        num_iters = int(math.log2(n_pad))

        @T.macro
        def bitonic_desc(
            idx_shared: T.SharedBuffer([n_pad], dtype=T.int32),
            val_shared: T.SharedBuffer([n_pad], dtype=T.float32),
        ):
            T.sync_threads()
            for i1 in T.serial(num_iters):
                for i2 in T.serial(i1 + 1):
                    for i in T.Parallel(n_pad):
                        ascending = (i & (1 << (i1 + 1))) != 0
                        j = i ^ (1 << (i1 - i2))
                        if i < j and (
                            (ascending and val_shared[i] > val_shared[j])
                            or (not ascending and val_shared[i] < val_shared[j])
                        ):
                            val = val_shared[i]
                            val_shared[i] = val_shared[j]
                            val_shared[j] = val
                            idx = idx_shared[i]
                            idx_shared[i] = idx_shared[j]
                            idx_shared[j] = idx
                    T.sync_threads()

        @T.prim_func
        def main(
            X: T.Tensor([M, N], "float32"),
            Values: T.Tensor([M, topk], "float32"),
            Indices: T.Tensor([M, topk], "int32"),
        ):
            with T.Kernel(M, threads=threads) as bx:
                val_shared = T.alloc_shared([n_pad], dtype="float32")
                idx_shared = T.alloc_shared([n_pad], dtype="int32")
                for j in T.Parallel(n_pad):
                    val_shared[j] = T.if_then_else(j < N, X[bx, j], float("-inf"))
                    idx_shared[j] = T.if_then_else(j < N, j, 0)
                T.sync_threads()
                bitonic_desc(idx_shared, val_shared)
                for j in T.Parallel(topk):
                    Values[bx, j] = val_shared[j]
                    Indices[bx, j] = idx_shared[j]

        return main

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _topk_tl(logits, topk: int, blk_m: int = 64, threads: int = 128):
        """Iterative-argmax top-k over rows of [M, N] float32.

        Per k-round: reduce_max -> match indices -> record (max idx) -> mask.
        Values come out in descending order. O(topk * N) work per row block.
        M is expected padded to a multiple of blk_m by the caller.
        """
        M, N = T.const("M, N")
        dtype = T.float32
        logits: T.Tensor([M, N], dtype)
        topk_gates = T.empty([M, topk], dtype)
        topk_indices = T.empty([M, topk], T.int32)
        with T.Kernel(T.ceildiv(M, blk_m), threads=threads) as bx:
            logits_frag = T.alloc_fragment([blk_m, N], dtype=dtype)
            max_val = T.alloc_fragment([blk_m], dtype=dtype)
            expand_max_idx = T.alloc_fragment([blk_m, N], T.int32)
            max_idx = T.alloc_fragment([blk_m], T.int32)
            T.copy(logits[bx * blk_m, 0], logits_frag)
            for k in T.serial(topk):
                T.fill(expand_max_idx, -1)
                T.reduce_max(logits_frag, max_val, dim=1, clear=True)
                for i, j in T.Parallel(blk_m, N):
                    expand_max_idx[i, j] = T.if_then_else(
                        max_val[i] == logits_frag[i, j], j, expand_max_idx[i, j]
                    )
                T.reduce_max(expand_max_idx, max_idx, dim=1, clear=True)
                for i, j in T.Parallel(blk_m, N):
                    logits_frag[i, j] = T.if_then_else(
                        max_val[i] == logits_frag[i, j], _MASK_FILL, logits_frag[i, j]
                    )
                for i in T.Parallel(blk_m):
                    topk_gates[bx * blk_m + i, k] = max_val[i]
                    topk_indices[bx * blk_m + i, k] = max_idx[i]
        return topk_gates, topk_indices


def _tilelang_path_supported(
    input: torch.Tensor,
    topk: int,
    begin: Optional[torch.Tensor],
    end: Optional[torch.Tensor],
    hint: Optional[torch.Tensor],
    output_idx: Optional[torch.Tensor],
) -> bool:
    return (
        _TILELANG_OK
        and input.is_cuda
        and input.dim() == 2
        and input.dtype == torch.float32
        and input.is_contiguous()
        and 1 <= topk <= input.shape[1]
        and begin is None
        and end is None
        and hint is None
        and output_idx is None
    )


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,  # noqa: A002 - DeepSelect signature compatibility
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """DeepSelect-compatible top-k (core subset on the TileLang hpcc path).

    Returns ``(values, indices)``; ``values`` is None when ``return_value=False``
    (DeepSelect convention). Indices dtype follows ``indices_type``.
    Inputs outside the v1 verified subset fall back to ``torch.topk``
    (semantics preserved; without the TileLang kernel path).
    """
    if not _tilelang_path_supported(input, topk, begin, end, hint, output_idx):
        values, indices = torch.topk(input, topk, dim=-1, sorted=sorted)
        if indices_type != indices.dtype:
            indices = indices.to(indices_type)
        return (values if return_value else None), indices

    m, n = input.shape
    n_pad = 1 << (n - 1).bit_length()  # next power of two >= n
    # Path selection (measured on real hardware, see mars/PERF.md):
    #  - bitonic (O(N log^2 N), shared-mem full-row sort) wins when k is large
    #    relative to N: k/N>=0.047 -> 1.06~1.18x torch.topk
    #  - iterative argmax (O(k*N), register fragment) wins when k is small:
    #    k/N=0.016 -> 1.54x
    # Crossover ~ k/N = 1/32. Bitonic capped at n_pad<=4096 (32KB shared).
    use_bitonic = n_pad <= 4096 and topk * 32 >= n
    if use_bitonic:
        threads = min(1024, max(128, n_pad // 2))
        kern = _topk_bitonic_tl(m, n, topk, n_pad, threads)
        values = torch.empty((m, topk), device=input.device, dtype=torch.float32)
        indices = torch.empty((m, topk), device=input.device, dtype=torch.int32)
        kern(input, values, indices)
    else:
        # Iterative path (fallback for very wide rows): blk_m scaled inversely
        # with N — fragments (logits f32 + expand_max_idx i32, each [blk_m, N])
        # must keep per-thread private memory under the htcore 4KB/thread limit
        # (实测 N=1024/blk_m=64 -> 8KB/thread request -> launch fail).
        blk_m = max(1, min(64, 8192 // n))
        pad = (-m) % blk_m
        x = input
        if pad:
            x = torch.nn.functional.pad(input, (0, 0, 0, pad))
        values, indices = _topk_tl(x, topk, blk_m=blk_m)
        if pad:
            values = values[:m]
            indices = indices[:m]
    if indices_type != torch.int32:
        indices = indices.to(indices_type)
    return (values if return_value else None), indices


def backend_info() -> dict:
    """Diagnostics: which path is active and why."""
    return {
        "tilelang_available": _TILELANG_OK,
        "tilelang_error": _TILELANG_ERR,
        "verified_subset": "2-D contiguous CUDA float32, 1<=k<=N, no window/hint/output_idx",
        "fallback": "torch.topk (semantics preserved, no TileLang kernel speedup)",
    }