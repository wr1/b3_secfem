"""Backend switch for b3_secfem: thin view on the single resolver :mod:`b3_core.backend` (plan A.1 / R11).

``backend`` is required per call (``"cpp"`` or ``"python"``); no environment read, no package default.
The C++ modules mirror their treeparse++ CLIs 1:1 (treeparsepp/pybind.hpp).
"""
from __future__ import annotations

from b3_core.backend import BACKENDS, cpp_module
from b3_core.backend import resolve as _resolve



def resolve(backend: str) -> str:
    return _resolve(backend)


__all__ = ["BACKENDS", "cpp_module", "resolve"]
