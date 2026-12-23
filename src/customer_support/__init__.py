"""Multi-Agent Customer Support System."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("multi-agent-customer-support")
except PackageNotFoundError:  # pragma: no cover - only when run from an uninstalled checkout
    __version__ = "0.1.0"

__all__ = ["__version__"]
