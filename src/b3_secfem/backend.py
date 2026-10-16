"""Backend switch for b3_secfem: thin view on the single resolver :mod:`b3_core.backend` (plan A.1 / R11).

``backend="cpp"`` per call, or ``B3_BACKEND=cpp`` in the environment; package default ``'python'``.
The C++ modules mirror their treeparse++ CLIs 1:1 (treeparsepp/pybind.hpp).
"""
from __future__ import annotations

from b3_core.backend import BACKENDS, cpp_module
from b3_core.backend import resolve as _resolve

DEFAULT = 'python'


def resolve(backend: str | None) -> str:
    return _resolve(backend, default=DEFAULT)


__all__ = ["BACKENDS", "DEFAULT", "cpp_module", "resolve"]
