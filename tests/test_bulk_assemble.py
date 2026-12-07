"""Bulk (numba/numpy) Voigt assembly matches the Python MFEM integrator."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mfem")
pytest.importorskip("scipy")

from b3_secfem.backends.bulk_assemble import (  # noqa: E402
    _HAS_NUMBA,
    assemble_voigt_bulk,
    tabulate_fes,
)
from b3_secfem.backends import mfem as mfem_be  # noqa: E402
from b3_secfem.materials import IsotropicMaterial  # noqa: E402


def _rect_mesh_and_C(nx=8, ny=6, degree=2):
    import mfem.ser as mfem

    import tempfile
    from pathlib import Path

    from b3_secfem.bench import make_rectangle_xdmf
    from b3_secfem.config import RegionMat, SectionInput

    mat = IsotropicMaterial(E=100e9, nu=0.3, rho=2000.0)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "m.xdmf"
        make_rectangle_xdmf(path, nx=nx, ny=ny)
        inp = SectionInput(
            mesh_path=path,
            region_materials={1: RegionMat(material=mat, frame=np.eye(3))},
            degree=degree,
            backend="mfem",
        )
        mesh, _tags, n_cells = mfem_be._load_mfem_mesh(inp)

    for e in range(n_cells):
        mesh.GetElement(e).SetAttribute(e + 1)
    mesh.Finalize()
    fec = mfem.H1_FECollection(degree, mesh.Dimension())
    fes = mfem.FiniteElementSpace(mesh, fec, 3)
    C = np.tile(mat.C_local(), (n_cells, 1, 1))
    return mesh, fes, C


@pytest.mark.parametrize(
    "test_kind,trial_kind", [("xy", "xy"), ("xy", "z"), ("z", "z")]
)
def test_bulk_matches_python_integrator(test_kind, trial_kind):
    mesh, fes, C = _rect_mesh_and_C()
    A_py = mfem_be._assemble_voigt_form(
        C, fes, test_kind, trial_kind, mesh=mesh, mode="python"
    )
    tabs = tabulate_fes(mesh, fes)
    engines = ["numpy"]
    if _HAS_NUMBA:
        engines.append("numba")
    for eng in engines:
        A_b = assemble_voigt_bulk(
            C, mesh, fes, test_kind, trial_kind, engine=eng, tables=tabs
        )
        # Frobenius relative (permutation-free: same DOF numbering)
        scale = max(np.linalg.norm(A_py.data), 1e-300)
        err = np.linalg.norm((A_py - A_b).data) / scale if (A_py - A_b).nnz else 0.0
        # denser check
        err = np.linalg.norm((A_py - A_b).toarray()) / max(
            np.linalg.norm(A_py.toarray()), 1e-300
        )
        assert err < 1e-10, f"{eng} {test_kind}/{trial_kind} rel err {err:.3e}"


def test_resolve_assembly():
    from b3_secfem.backends.bulk_assemble import resolve_assembly

    assert resolve_assembly("bulk") == ("numba" if _HAS_NUMBA else "numpy")
    assert resolve_assembly("numpy") == "numpy"
    assert resolve_assembly("python") == "python"
    with pytest.raises(ValueError, match="assembly="):
        resolve_assembly("fast")


def test_assembly_is_an_input_not_an_env_knob(tmp_path, monkeypatch):
    """SectionInput.assembly picks the engine; the old env var is not read; engines agree on K."""
    from b3_secfem import solve
    from b3_secfem.bench import make_rectangle_xdmf
    from b3_secfem.config import RegionMat, SectionInput

    monkeypatch.setenv("B3_SECFEM_MFEM_ASSEMBLE", "no-such-engine")
    p = tmp_path / "r.xdmf"
    make_rectangle_xdmf(p, nx=6, ny=4)
    mat = IsotropicMaterial(E=100e9, nu=0.3, rho=2000.0)
    regions = {1: RegionMat(material=mat, frame=np.eye(3))}
    K = {
        a: np.asarray(
            solve(
                SectionInput(mesh_path=p, region_materials=regions, assembly=a),
                backend="mfem",
            ).K
        )
        for a in ("python", "numpy")
    }
    np.testing.assert_allclose(
        K["numpy"], K["python"], rtol=0.0, atol=1e-9 * np.abs(K["python"]).max()
    )
    with pytest.raises(ValueError):
        SectionInput(mesh_path=p, region_materials=regions, assembly="fast")
