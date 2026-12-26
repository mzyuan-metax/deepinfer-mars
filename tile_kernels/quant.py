"""Mars shim — tile_kernels.quant (reference quant helpers; not used in kernel
compile path). Stubs raise if actually called at runtime (Phase 2 will implement)."""


def per_token_cast(*a, **k):
    raise NotImplementedError("tile_kernels.quant.per_token_cast: Mars shim (Phase 2)")
