"""Native PyTorch audio distances with an optional TorchMetrics interface."""

from typing import TYPE_CHECKING, Any

from ._api import distance, distance_batch
from .functional import zimtohrli

if TYPE_CHECKING:
    from .metric import Zimtohrli

__all__ = ["Zimtohrli", "zimtohrli", "distance", "distance_batch"]


def __getattr__(name: str) -> Any:
    if name == "Zimtohrli":
        from .metric import Zimtohrli

        return Zimtohrli
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
