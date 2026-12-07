"""Missing density is an error in the ANBA runner and the validation material loader."""

import importlib.util
import sys
from pathlib import Path

import pytest


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_EX = Path(__file__).parents[1] / "examples"
_anba = _load(_EX / "anba_runner.py", "anba_runner_under_test")
_common = _load(
    _EX / "validation" / "_common.py", "secfem_validation_common_under_test"
)


def test_anba_require_rho_rejects_a_missing_density():
    with pytest.raises(ValueError, match="no rho"):
        _anba.require_rho(
            {"type": "isotropic", "E": 1.0, "nu": 0.3, "name": "adhesive"}
        )
    assert _anba.require_rho({"type": "isotropic", "rho": 1200.0}) == 1200.0


def test_mat_from_dict_rejects_a_missing_density():
    card = dict(
        E1=1,
        E2=1,
        E3=1,
        G12=1,
        G13=1,
        G23=1,
        nu12=0.2,
        nu13=0.2,
        nu23=0.2,
        name="adhesive",
    )
    with pytest.raises(ValueError, match="no rho"):
        _common.mat_from_dict(card)
