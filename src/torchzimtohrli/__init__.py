"""Native PyTorch Zimtohrli perceptual audio dissimilarity with optional TorchMetrics."""

from typing import TYPE_CHECKING, Any

from .functional import ZimtohrliDetails, zimtohrli, zimtohrli_details, zimtohrli_to_mos

if TYPE_CHECKING:
    from .metric import Zimtohrli

__all__ = [
    "Zimtohrli",
    "ZimtohrliDetails",
    "zimtohrli",
    "zimtohrli_details",
    "zimtohrli_to_mos",
]


def __getattr__(name: str) -> Any:
    if name == "Zimtohrli":
        from .metric import Zimtohrli

        globals()["Zimtohrli"] = Zimtohrli
        return Zimtohrli
    if name == "__version__":
        from importlib import metadata

        try:
            ver = metadata.version("torchzimtohrli")
        except metadata.PackageNotFoundError:
            ver = "0+unknown"
        globals()["__version__"] = ver
        return ver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*__all__, "__version__"])
