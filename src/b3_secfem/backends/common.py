"""Shared constants and helpers for all backends.

These are pure-Python (numpy) and independent of any FEM library.
"""

from __future__ import annotations

from typing import Any

import numpy as np


STAGE1_MODES = (2, 3, 4, 5)  # Fz, Mx, My, Mz
STAGE2_MODES = (0, 1)  # Vx, Vy
ALL_MODES = (0, 1, 2, 3, 4, 5)


def get_backend_name_from_inp(inp: Any) -> str:
    """Return backend string from a SectionInput (or object with .backend)."""
    return getattr(inp, "backend", "fenicsx")


def _stiffness_triplet(
    mat: Any, frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(C_global, C_mat, C_local) for one ply frame (columns e1, e2, e3; b3_mat bond / rotate).

    ``C_global = T C_local T.T`` maps global strain to global stress.
    ``C_mat = C_local @ T.T`` maps global strain to material-frame stress.
    """
    from b3_mat.matdb_json import bond

    C_local = mat.C_local()
    T = bond(frame)
    return T @ C_local @ T.T, C_local @ T.T, C_local


def per_cell_arrays(
    inp: Any, n_cells: int, cell_tags: Any | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-cell C, C_mat, C_local (n,6,6) and rho (n,) from SectionInput.

    ``C`` is global-frame. ``C_mat = C_local @ T.T`` so ``sigma_mat = C_mat @
    eps_global``. ``C_local`` is unrotated ply stiffness so ``eps_mat =
    C_local^{-1} @ sigma_mat``.

    ``cell_tags`` is optional backend payload with ``.indices`` / ``.values``
    (dolfinx MeshTags) or a SimpleNamespace with the same fields (mfem).
    """
    C = np.zeros((n_cells, 6, 6))
    Cmat = np.zeros((n_cells, 6, 6))
    Clocal = np.zeros((n_cells, 6, 6))
    rho = np.zeros(n_cells)

    if inp.per_cell_material is not None:
        for k, mat in enumerate(inp.per_cell_material):
            C[k], Cmat[k], Clocal[k] = _stiffness_triplet(mat, inp.per_cell_frame[k])
            rho[k] = mat.rho
        return C, Cmat, Clocal, rho

    if inp.region_materials is None:
        msg = "no per-cell or region material specification"
        raise ValueError(msg)

    default_tag = next(iter(inp.region_materials))
    tags_per_cell = np.full(n_cells, default_tag, dtype=np.int64)
    if cell_tags is not None:
        tags_per_cell[cell_tags.indices] = cell_tags.values
    elif len(inp.region_materials) > 1:
        msg = (
            "region_materials specifies multiple regions but mesh has no "
            "cell tags; either tag the mesh or supply per_cell_material"
        )
        raise ValueError(msg)

    # One rotate per unique region tag (not per cell).
    for tag, rm in inp.region_materials.items():
        mask = tags_per_cell == int(tag)
        if not mask.any():
            continue
        C_rot, C_mat, C_loc = _stiffness_triplet(rm.material, rm.frame)
        C[mask] = C_rot
        Cmat[mask] = C_mat
        Clocal[mask] = C_loc
        rho[mask] = rm.material.rho

    missing = ~np.isin(tags_per_cell, list(inp.region_materials.keys()))
    if missing.any():
        bad = int(tags_per_cell[missing][0])
        msg = f"cell tag {bad} has no region material"
        raise KeyError(msg)
    return C, Cmat, Clocal, rho
