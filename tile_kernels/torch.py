"""Mars shim — tile_kernels.torch (reference cast helpers; not used in kernel
compile path)."""


def cast(*a, **k):
    raise NotImplementedError("tile_kernels.torch.cast: Mars shim (Phase 2)")


def cast_back(*a, **k):
    raise NotImplementedError("tile_kernels.torch.cast_back: Mars shim (Phase 2)")
