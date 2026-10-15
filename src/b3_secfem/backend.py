"""Backend switch: Python (default) or the C++ ports via their pybind11 modules.

``backend="cpp"`` per call, or ``B3_BACKEND=cpp`` in the environment. The C++ modules
(b3_mshpp, b3_drp2pp, secfempp) mirror their treeparse++ CLIs 1:1 (treeparsepp/pybind.hpp);
build them with ``-D<PROJECT>_PYTHON=ON`` and put the build dir on PYTHONPATH.
"""
from __future__ import annotations

import importlib
import os

BACKENDS = ("python", "cpp")


def resolve(backend: str | None) -> str:
    b = (backend or os.environ.get("B3_BACKEND") or "python").lower()
    b = {"py": "python"}.get(b, b)  # same alias as b3_drp2.backend
    if b not in BACKENDS:
        raise ValueError(f"backend={b!r} not in {BACKENDS}")
    return b


def cpp_module(name: str):
    """Import a C++ module, with a build hint when it is missing."""
    try:
        return importlib.import_module(name)
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            f"backend='cpp' needs the {name} Python module: build {name} with "
            f"-D{name.upper()}_PYTHON=ON and add its build dir to PYTHONPATH") from e
