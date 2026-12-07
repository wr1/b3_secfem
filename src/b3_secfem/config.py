"""Pydantic input schemas for b3_secfem."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .materials import IsotropicMaterial, Material, OrthotropicMaterial


def as_frame(f: Any, what: str = "frame") -> np.ndarray:
    """(3, 3) ply frame, columns e1 (fibre), e2 (in-ply transverse), e3 (normal) in section coordinates (x, y in the
    plane, z = beam axis); checked right-handed orthonormal by :func:`b3_mat.matdb_json.frame_from_vectors`."""
    from b3_mat.matdb_json import frame_from_vectors

    a = np.asarray(f, dtype=float)
    if a.shape != (3, 3):
        raise ValueError(
            f"{what}: want a (3, 3) frame (columns e1, e2, e3), got shape {a.shape}"
        )
    return frame_from_vectors(a[:, 0], a[:, 1], a[:, 2])


class RegionMat(BaseModel):
    """Material + ply frame assigned to a tagged region of the mesh.

    ``frame`` (3, 3): columns e1 (card axis 1, fibre), e2, e3 in section coordinates; required (vectors, no angles,
    no identity default — pass ``numpy.eye(3)`` for card axes on the section axes)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    material: Material
    frame: np.ndarray

    @field_validator("frame", mode="before")
    @classmethod
    def _frame(cls, v: Any) -> np.ndarray:
        return as_frame(v, "RegionMat.frame")


class SectionInput(BaseModel):
    """Top-level input for a single cross-section solve.

    The ``region_materials`` and ``per_cell_*`` specification modes are
    mutually exclusive: supply exactly one of them (not both). Supplying
    both raises ``ValueError`` at model construction time:
    "SectionInput: provide either region_materials OR per_cell_material, not both".

    1. Region-based (the common case): ``region_materials`` maps integer
       region tag -> RegionMat. The mesh is expected to carry per-cell
       region tags.
    2. Per-cell arrays (gxbeam-style): pass lists/arrays of length n_cells
       in the ``per_cell_*`` fields.

    Mode is chosen at solve time by which (exactly one) set of fields is
    populated.

    The ``backend`` field selects the FEM engine (default "fenicsx" for
    dolfinx/UFL/PETSc; "mfem" for PyMFEM serial). Both produce numerically
    equivalent K/M/centres/recovery fields on the same input.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    mesh_path: Path = Field(
        ..., description="XDMF mesh file (or VTU via mesh.from_gxbeam_vtu)"
    )
    degree: int = Field(2, ge=1, le=3, description="CG polynomial degree")
    backend: Literal["fenicsx", "mfem"] = Field(
        "fenicsx",
        description="FEM backend: 'fenicsx' (default, requires dolfinx) or 'mfem' (PyMFEM)",
    )
    # fenicsx-only: how to invert the singular in-plane operator E.
    # Medium/small invsec sections often pay more for GAMG *setup* than for the
    # few CG iterations; "lu" (direct, with a tiny shift for the 4-D kernel) and
    # "ilu" (cheap preconditioner) are better throughput defaults for that size.
    # mfem always uses a bordered KKT factorisation and ignores this field.
    linear_solver: Literal["auto", "gamg", "lu", "ilu"] = Field(
        "auto",
        description=(
            "fenicsx linear solver for E: 'auto' ('lu' when ndof < 20000, else "
            "'gamg'), 'gamg' (CG+GAMG, always), 'lu' (direct, shifted), or "
            "'ilu' (CG+ILU). An explicit choice is honoured (no environment "
            "override). Ignored by mfem."
        ),
    )

    assembly: Literal["bulk", "numba", "numpy", "python"] = Field(
        "bulk",
        description=(
            "mfem operator assembly: 'bulk' (numba when importable, else numpy), "
            "'numba' (raises when numba is missing), 'numpy', or 'python' (the original "
            "per-element integrator). Same bilinear form, results differ by summation "
            "order. Ignored by fenicsx and secfempp."
        ),
    )

    region_materials: dict[int, RegionMat] | None = None

    per_cell_material: list[Material] | None = None
    #: (n_cells, 3, 3) ply frames (columns e1, e2, e3, section coordinates); required with per_cell_material
    per_cell_frame: np.ndarray | None = None

    @model_validator(mode="after")
    def _check_inputs(self) -> SectionInput:
        a = self.region_materials is not None
        b = self.per_cell_material is not None
        if a and b:
            msg = "SectionInput: provide either region_materials OR per_cell_material, not both"
            raise ValueError(msg)
        if not (a or b):
            msg = "must supply either region_materials or per_cell_material"
            raise ValueError(msg)
        if b:
            n = len(self.per_cell_material)
            if self.per_cell_frame is None:
                raise ValueError(
                    f"per_cell_frame (n_cells, 3, 3) is required with per_cell_material ({n} cells)"
                )
            f = np.asarray(self.per_cell_frame, dtype=float)
            if f.shape != (n, 3, 3):
                raise ValueError(
                    f"per_cell_frame shape {f.shape} does not match (n_cells={n}, 3, 3)"
                )
            self.per_cell_frame = np.stack(
                [as_frame(f[k], f"per_cell_frame[{k}]") for k in range(n)]
            )
        elif self.per_cell_frame is not None:
            raise ValueError("per_cell_frame without per_cell_material")
        return self


def materials_from_b3_mat(mat: Any) -> Material:
    """Convert a b3_mat material to its b3_secfem twin.

    Prefer ``isinstance`` against real ``b3_mat`` classes when the package is
    importable; fall back to class-name matching so ``b3_mat`` stays optional.
    """
    try:
        from b3_mat import IsotropicMaterial as B3Iso
        from b3_mat import OrthotropicMaterial as B3Ortho
    except ImportError:
        B3Iso = B3Ortho = ()  # type: ignore[misc, assignment]

    if B3Iso and isinstance(mat, B3Iso):
        return IsotropicMaterial(E=mat.E, nu=mat.nu, rho=mat.rho, name=mat.name)
    if B3Ortho and isinstance(mat, B3Ortho):
        return OrthotropicMaterial.from_b3_mat(mat)

    # Name fallback for stubs / when b3_mat is not installed
    cls_name = type(mat).__name__
    if cls_name == "IsotropicMaterial":
        return IsotropicMaterial(E=mat.E, nu=mat.nu, rho=mat.rho, name=mat.name)
    if cls_name == "OrthotropicMaterial":
        return OrthotropicMaterial.from_b3_mat(mat)
    msg = f"unsupported b3_mat material type: {cls_name}"
    raise TypeError(msg)
