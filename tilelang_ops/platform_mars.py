"""Mars HTHPCC port — minimal PLATFORM stub for cache_common (Phase 1).
DeepInfer's `from deepinfer import PLATFORM` is redirected here in the staging
tree. Only `fp8_sf_type` is referenced (alloc_kv_load_output, runtime path)."""


class _PlatformMars:
    is_gpu = True
    is_npu = False
    # UE8M0 scale stored as uint8 on Mars (matches tilelang.hpcc have_pdl/have_tma semantics).
    fp8_sf_type_attr = "uint8"

    @property
    def fp8_sf_type(self):
        import torch
        return torch.uint8


PLATFORM = _PlatformMars()
