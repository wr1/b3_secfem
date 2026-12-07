"""Frozen mfem K, M and centres on two isotropic sections (regression guard for refactors).

The meshes come from ``b3_secfem.geometry`` and go through the same file reader
the solver uses, so the test needs neither dolfinx nor a FE install beyond mfem.
Regenerate the fixture after an intended numerical change with::

    python tests/test_golden_mfem.py --write

Tolerance: K and M entries that are zero by symmetry come out as round-off
(1e-8 .. 1e-38) next to diagonals of 1e9, so the comparison is relative to the
largest entry of the matrix, not entry-wise relative.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_GOLDEN = Path(__file__).resolve().parent / "data" / "golden_mfem.json"

_STEEL = dict(E=210e9, nu=0.3, rho=7850.0)
_ALU = dict(E=70e9, nu=0.33, rho=2700.0)

#: |got - ref| <= RTOL * max|ref| per matrix; centres are metres
RTOL = 1e-9
CENTRE_ATOL = 1e-10


def _cases():
    return {
        "rectangle_12x8": dict(
            a=0.2, b=0.1, nx=12, ny=8, split=False, materials={"1": _STEEL}
        ),
        "strip_two_region": dict(
            a=0.2,
            b=0.04,
            nx=12,
            ny=4,
            split=True,
            materials={"1": _STEEL, "2": _ALU},
        ),
    }


def _solve_case(name: str, spec: dict, tmp: Path) -> dict:
    from b3_secfem import IsotropicMaterial, RegionMat, SectionInput, solve
    from b3_secfem.geometry import rectangle

    mesh, _info = rectangle(spec["a"], spec["b"], spec["nx"], spec["ny"])
    # column index i of each cell: the right half is region 2 in the split case
    col = np.arange(mesh.cells.shape[0]) % spec["nx"]
    tags = np.where(spec["split"] & (col >= spec["nx"] // 2), 2, 1).astype(np.int32)
    path = dataclasses.replace(mesh, cell_tags=tags).write(tmp / f"{name}.xdmf")
    regions = {
        int(tag): RegionMat(material=IsotropicMaterial(**mat), frame=np.eye(3))
        for tag, mat in spec["materials"].items()
    }
    res = solve(
        SectionInput(mesh_path=path, region_materials=regions, degree=2),
        backend="mfem",
    )
    return {
        "K": np.asarray(res.K, dtype=float).tolist(),
        "M": np.asarray(res.M, dtype=float).tolist(),
        "tension_center": [float(x) for x in res.tension_center],
        "mass_center": [float(x) for x in res.mass_center],
        "shear_center": [float(x) for x in res.shear_center],
    }


def _write(dest: Path) -> None:
    import tempfile

    payload = {}
    with tempfile.TemporaryDirectory() as td:
        for name, spec in _cases().items():
            payload[name] = _solve_case(name, spec, Path(td))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n")


def _assert_matrix(got, ref, what: str) -> None:
    got, ref = np.asarray(got), np.asarray(ref)
    np.testing.assert_allclose(
        got, ref, rtol=0.0, atol=RTOL * np.abs(ref).max(), err_msg=what
    )


def test_golden_mfem_k_m_centres(tmp_path):
    pytest.importorskip("mfem.ser")
    if not _GOLDEN.is_file():
        pytest.skip(f"missing {_GOLDEN}; regenerate with --write")
    golden = json.loads(_GOLDEN.read_text())
    for name, spec in _cases().items():
        got = _solve_case(name, spec, tmp_path)
        ref = golden[name]
        _assert_matrix(got["K"], ref["K"], f"{name}: K")
        _assert_matrix(got["M"], ref["M"], f"{name}: M")
        for key in ("tension_center", "mass_center", "shear_center"):
            np.testing.assert_allclose(
                got[key], ref[key], atol=CENTRE_ATOL, err_msg=f"{name}: {key}"
            )


if __name__ == "__main__":
    if "--write" not in sys.argv:
        print("usage: python tests/test_golden_mfem.py --write", file=sys.stderr)
        raise SystemExit(2)
    _write(_GOLDEN)
    print(f"wrote {_GOLDEN}")
