"""DeepSelect-Mars package — DeepSeek DeepSelect TopK port for Mars HTHPCC."""
from .topk_mars import topk, backend_info  # noqa: F401

__all__ = ["topk", "backend_info"]