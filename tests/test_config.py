"""Pydantic config tests."""

from __future__ import annotations

from b3_secfem.adapters import anba_frame
import numpy as np
import pytest

from b3_secfem.config import RegionMat, SectionInput
from b3_secfem.materials import IsotropicMaterial


def _iso():
    return IsotropicMaterial(E=70e9, nu=0.33, rho=2700.0)


def test_region_materials_path():
    inp = SectionInput(
        mesh_path="x.xdmf",
        region_materials={1: RegionMat(material=_iso(), frame=anba_frame(0.0, 15.0))},
    )
    assert np.allclose(inp.region_materials[1].frame, anba_frame(0.0, 15.0))
    assert inp.linear_solver == "auto"


def test_linear_solver_option():
    inp = SectionInput(
        mesh_path="x.xdmf",
        region_materials={1: RegionMat(material=_iso(), frame=np.eye(3))},
        linear_solver="lu",
    )
    assert inp.linear_solver == "lu"
    with pytest.raises(ValueError):  # pydantic ValidationError
        SectionInput(
            mesh_path="x.xdmf",
            region_materials={1: RegionMat(material=_iso(), frame=np.eye(3))},
            linear_solver="not-a-solver",
        )


def test_per_cell_path():
    n = 5
    inp = SectionInput(
        mesh_path="x.xdmf",
        per_cell_material=[_iso()] * n,
        per_cell_frame=np.tile(np.eye(3), (n, 1, 1)),
    )
    assert len(inp.per_cell_material) == n


def test_at_least_one_input_required():
    with pytest.raises(ValueError, match="must supply"):
        SectionInput(mesh_path="x.xdmf")


def test_per_cell_size_mismatch_rejected():
    with pytest.raises(ValueError, match="does not match"):
        SectionInput(
            mesh_path="x.xdmf",
            per_cell_material=[_iso()] * 3,
            per_cell_frame=np.tile(np.eye(3), (5, 1, 1)),
        )


def test_frames_are_required_and_checked():
    with pytest.raises(ValueError, match="per_cell_frame"):
        SectionInput(mesh_path="x.xdmf", per_cell_material=[_iso()] * 2)
    with pytest.raises(ValueError):
        RegionMat(material=_iso())
    with pytest.raises(ValueError, match="right-handed"):
        RegionMat(material=_iso(), frame=np.diag([1.0, 1.0, -1.0]))


def test_unknown_keys_are_rejected():
    """SectionInput, RegionMat and the materials are strict: a typo is an error, not a no-op."""
    regions = {1: RegionMat(material=_iso(), frame=np.eye(3))}
    with pytest.raises(ValueError, match="linear_solvr"):
        SectionInput(mesh_path="x.xdmf", region_materials=regions, linear_solvr="lu")
    with pytest.raises(ValueError, match="beta_deg"):
        RegionMat(material=_iso(), frame=np.eye(3), beta_deg=10.0)
    with pytest.raises(ValueError, match="mu"):
        IsotropicMaterial(E=70e9, nu=0.33, rho=2700.0, mu=1.0)
