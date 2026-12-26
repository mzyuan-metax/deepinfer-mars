"""Mars HTHPCC port — minimal tile_kernels shim (Phase 1).

DeepInfer's kernels import `tile_kernels` (a DeepSeek-internal package, not
vendored / not on public PyPI). For Phase 1 (kernel compile portability) only
`get_num_sms` is actually called at compile time (candidate_blocks.py:26); the
rest are no-op / stub surfaces so `import tile_kernels` and its submodules
resolve. Runtime/integration use (Phase 2) will need real implementations.
"""
import os

_NUM_SMS_CACHE = None


def get_num_sms() -> int:
    """SM/CU count of the current Mars GPU (htcore1000 = 104)."""
    global _NUM_SMS_CACHE
    if _NUM_SMS_CACHE is None:
        try:
            import torch
            if torch.cuda.is_available():
                _NUM_SMS_CACHE = int(torch.cuda.get_device_properties(0).multi_processor_count)
        except Exception:
            pass
        if _NUM_SMS_CACHE is None:
            _NUM_SMS_CACHE = int(os.environ.get("MARS_NUM_SMS", "104"))
    return _NUM_SMS_CACHE


def set_num_sms(n):  # no-op shim
    global _NUM_SMS_CACHE
    _NUM_SMS_CACHE = int(n)


def get_max_ub_per_vector_core():  # stub
    return 0


def get_num_vec_cores():  # stub
    return 1


def set_pdl(*a, **k):  # no-op (hpcc have_pdl handled by tilelang backend)
    return None


def set_token_alignment(*a, **k):  # no-op shim
    return None


def use_deterministic_algorithms(*a, **k):  # no-op shim
    return None
