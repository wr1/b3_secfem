"""Per-cell strain and stress field recovery for the Saint-Venant problem.

This module provides two related but distinct recoveries:

1. Kinematic basis fields (``recover_strains``)
   The 6 fields whose total Voigt strains ``eps_total^(i)`` are the ones
   used internally to build the resultant matrix R and the energy matrix
   that yield K = R @ inv(S_energy) @ R^T.  These correspond to the unit
   generalised-strain assumptions (unit ε_zz, unit κ_x, unit κ_y, unit κ_z,
   plus the bending kinematics that drive the shear chains).

2. Applied unit-load fields (``recover_unit_load_strains``)
   The actual 3D strain/stress distributions that arise under the six
   *applied unit load cases* [Fx=1, Fy=1, Fz=1, Mx=1, My=1, Mz=1] at the
   section origin.  These are obtained by inverting the basis-resultant
   matrix:

       gamma = inv(R) @ e_k
       eps_k = Σ_i gamma[i] * basis_eps[i]
       sig_k = Σ_i gamma[i] * basis_sig[i]

   where R is the 6x6 basis-resultant matrix stored on the
   ``SectionResult``. (``inv(K)`` is the wrong weighting: the chain basis
   amplitudes are not generalised strains — see solver.py.)

The two sets of fields are related but not identical.  Most engineering
use cases (fatigue, damage, sub-modelling) want the unit-load version.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from .backends.common import ALL_MODES, STAGE2_MODES
from .result import SectionResult


class StrainField(BaseModel):
    """Per-cell Voigt strain and stress for the 6 *kinematic basis* fields.

    These are the fields whose total Voigt strains ``eps_total^(i)`` are the
    ones used internally by the solver to assemble the resultant matrix R
    (columns) and the energy matrix (see solver._assemble_resultants and
    _assemble_energy_matrix).  They correspond one-to-one with the six
    generalised-strain assumptions (unit axial strain, unit curvatures κ_x/κ_y,
    unit twist rate κ_z, and the two bending kinematics that drive the shear
    chains).

    Most users who want "stress under unit Fx / unit Mz ..." should call
    ``recover_unit_load_strains`` instead.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    epsilon: np.ndarray  # (6, n_cells, 6) Voigt strain (engineering shears)
    sigma: np.ndarray  # (6, n_cells, 6) Voigt stress
    cell_areas: np.ndarray  # (n_cells,)
    epsilon_mat: np.ndarray | None = None
    """(6, n_cells, 6) Voigt strain in the local (material) frame, or None
    when the backend did not supply C_local / C_mat."""
    sigma_mat: np.ndarray | None = None
    """(6, n_cells, 6) Voigt stress in the local (material) frame, or None
    when the backend did not supply C_mat."""


class UnitLoadStrainField(BaseModel):
    """Per-cell Voigt strain and stress for the 6 *applied unit load cases*.

    Ordering matches the 6x6 K: [Fx, Fy, Fz, Mx, My, Mz].

    These fields are the actual 3D strain/stress distributions that arise when
    a unit force or moment (one of the six standard load cases applied at the
    section origin) is imposed.  They are obtained from the kinematic basis
    fields by inverting the basis-resultant matrix R:

        gamma = inv(R) @ e_k
        eps_k = Sum_i gamma[i] * basis_eps[i]
        sig_k = Sum_i gamma[i] * basis_sig[i]

    where R is the 6x6 basis-resultant matrix stored on the SectionResult.
    (inv(K) is the wrong weighting: the chain basis amplitudes are not
    generalised strains -- see solver.py.)

    The integrated resultants of each of the six recovered fields must
    recover the corresponding unit load vector (the single strongest
    verification of the whole pipeline).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    epsilon: np.ndarray  # (6, n_cells, 6) Voigt strain (engineering shears)
    sigma: np.ndarray  # (6, n_cells, 6) Voigt stress
    cell_areas: np.ndarray  # (n_cells,)
    epsilon_mat: np.ndarray | None = None
    """(6, n_cells, 6) Voigt strain in the local (material) frame."""
    sigma_mat: np.ndarray | None = None
    """(6, n_cells, 6) Voigt stress in the local (material) frame."""
    epsilon_xy: np.ndarray | None = None
    """backend='secfempp': (n_cells, 6) Voigt strain of the unit in-plane engineering shear (gamma_xy = 1, the
    ``K_section_xy`` cell problem), cell-averaged like the six unit loads; global frame."""
    sigma_xy: np.ndarray | None = None
    """backend='secfempp': (n_cells, 6) Voigt stress of the unit in-plane shear case; global frame."""


def recover_strains(result: SectionResult) -> StrainField:
    """Recover per-cell Voigt strain / stress for the 6 kinematic basis fields.

    Returns the six fields whose total Voigt strains ``eps_total^(i)`` are the
    ones used internally by the solver to build the resultant matrix R (its
    columns) and the energy matrix that together produce K.  These correspond
    to the unit generalised-strain assumptions listed in theory.md.

    For the actual strain and stress distributions under the six *applied*
    unit load cases (Fx=1, Fy=1, Fz=1, Mx=1, My=1, Mz=1) use
    ``recover_unit_load_strains`` instead.

    Dispatches on ``result.backend``: mfem results route to the mfem
    backend's own recovery (same contract, same cell ordering semantics).
    """
    if getattr(result, "backend", "fenicsx") == "mfem":
        from .backends import mfem as _mfem_backend

        return _mfem_backend.recover_strains(result)

    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import assemble_vector

    from .backends.fenicsx.forms import total_strain_voigt

    if result.u_solutions is None or result.C_func is None or result.mesh is None:
        msg = "result lacks dolfinx state (was it constructed manually?)"
        raise ValueError(msg)

    mesh = result.mesh
    Q_func = result.C_func
    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    cell_areas = _cell_areas(mesh)

    eps = np.zeros((6, n_cells, 6))
    epsM = np.zeros((6, n_cells, 6))
    sig = np.zeros((6, n_cells, 6))
    sigM = np.zeros((6, n_cells, 6))

    C_arr = Q_func.x.array.reshape(n_cells, 6, 6)
    C_arrM = (
        result.Cmat_func.x.array.reshape(n_cells, 6, 6)
        if result.Cmat_func is not None
        else None
    )
    C_arrLocal = (
        result.Clocal_func.x.array.reshape(n_cells, 6, 6)
        if result.Clocal_func is not None
        else None
    )

    # Vector DG0: one form per mode (6 Voigt components) instead of 36 scalars.
    W = fem.functionspace(mesh, ("DG", 0, (6,)))
    v6 = ufl.TestFunction(W)

    primary = result.u_solutions
    if result.d0_solutions is None:
        raise ValueError(
            "result lacks d0_solutions (fenicsx solve state); recovery needs the solved d_0 fields"
        )
    for i in ALL_MODES:
        if primary[i] is None:
            continue
        d0 = result.d0_solutions[i]
        if i in STAGE2_MODES:
            # shear: d_1 is the corresponding bending warping
            bending_idx = 4 if i == 0 else 3
            d1 = primary[bending_idx]
            d2 = primary[i]
        else:
            d1 = primary[i]
            d2 = None
        eps_total = total_strain_voigt(i, d0, d1, d2)

        form = fem.form(ufl.inner(v6, eps_total) * ufl.dx)
        b = assemble_vector(form)
        b.assemble()
        cell_eps = b.array.reshape(n_cells, 6) / cell_areas[:, None]
        eps[i, :, :] = cell_eps
        sig[i, :, :] = np.einsum("cij,cj->ci", C_arr, cell_eps)
        if C_arrM is not None:
            sigM[i, :, :] = np.einsum("cij,cj->ci", C_arrM, cell_eps)
            # eps_mat is the strain paired with sigma_mat: sigma_mat =
            # C_local @ eps_mat, so eps_mat = C_local^{-1} @ sigma_mat.
            # Using the global eps here (as sigma_mat does) would mix
            # reference frames for any rotated anisotropic ply.
            if C_arrLocal is not None:
                # (n,6,6) @ (n,6,1) so the gufunc core is (m,m),(m,1) not (N,6).
                epsM[i, :, :] = np.linalg.solve(C_arrLocal, sigM[i, :, :, np.newaxis])[
                    ..., 0
                ]

    have_mat = C_arrM is not None and C_arrLocal is not None
    return StrainField(
        epsilon=eps,
        sigma=sig,
        cell_areas=cell_areas,
        epsilon_mat=epsM if have_mat else None,
        sigma_mat=sigM if have_mat else None,
    )


def assemble_resultants_from_sigma(
    sigma: np.ndarray,
    mesh: Any,
    cell_areas: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate one recovered Voigt stress field to [Fx, Fy, Fz, Mx, My, Mz].

    ``sigma`` is shape ``(n_cells, 6)``. Integrands match
    ``solver._assemble_resultants``:

        Fx = ∫ σ_xz dA,  Fy = ∫ σ_yz dA,  Fz = ∫ σ_zz dA,
        Mx = ∫ y σ_zz dA, My = ∫ −x σ_zz dA,
        Mz = ∫ (x σ_yz − y σ_xz) dA.

    ``cell_areas`` is accepted for API symmetry and unused: the UFL forms
    integrate against the mesh measure.
    """
    del cell_areas
    import ufl
    from dolfinx import fem

    n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    if sigma.shape != (n_cells, 6):
        msg = f"sigma shape {sigma.shape} != ({n_cells}, 6)"
        raise ValueError(msg)

    Q = fem.functionspace(mesh, ("DG", 0, (6,)))
    sig_func = fem.Function(Q, name="sigma_recovered")
    sig_func.x.array[:] = np.asarray(sigma, dtype=float).ravel()
    sig_func.x.scatter_forward()

    x = ufl.SpatialCoordinate(mesh)
    sv = ufl.as_vector([sig_func[i] for i in range(6)])
    forms = [
        sv[4],
        sv[3],
        sv[2],
        x[1] * sv[2],
        -x[0] * sv[2],
        x[0] * sv[3] - x[1] * sv[4],
    ]
    R = np.zeros(6)
    for a, integrand in enumerate(forms):
        R[a] = float(fem.assemble_scalar(fem.form(integrand * ufl.dx)))
    return R


def _cell_areas(mesh: Any) -> np.ndarray:
    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import assemble_vector

    DG0 = fem.functionspace(mesh, ("DG", 0))
    v = ufl.TestFunction(DG0)
    f = fem.form(v * ufl.dx)
    b = assemble_vector(f)
    b.assemble()
    return b.array.copy()


def recover_unit_load_strains(result: SectionResult) -> UnitLoadStrainField:
    """Recover per-cell Voigt strain / stress for the 6 applied unit load cases.

    For each standard load case k (Fx=1, Fy=1, Fz=1, Mx=1, My=1, Mz=1 applied
    at the section origin) the basis-field amplitudes are

        gamma = inv(R) @ e_k

    where R is the 6x6 basis-resultant matrix stored on the SectionResult
    (R[a, i] = a-th generalised-force resultant of the i-th chain-basis
    strain field) and e_k is the k-th unit vector.  The strain and stress
    fields are then the linear combination of the six kinematic basis fields:

        eps_k = Sum_i gamma[i] * basis_eps[i]
        sig_k = Sum_i gamma[i] * basis_sig[i]

    The integrated resultants of each of the six recovered fields must
    reproduce the corresponding unit load vector (within numerical tolerance).
    This is the single strongest verification of the whole pipeline.

    The returned arrays have shape (6, n_cells, 6) with the same Voigt
    convention and cell ordering as ``recover_strains``.
    """
    if (
        getattr(result, "unit_load", None) is not None
    ):  # backend='secfempp': recovered in C++
        return result.unit_load
    if (
        result.R is None
        or result.u_solutions is None
        or result.C_func is None
        or result.mesh is None
    ):
        msg = "result lacks dolfinx state or basis-resultant R (was it constructed manually?)"
        raise ValueError(msg)

    basis = recover_strains(result)
    eps_b = basis.epsilon
    sig_b = basis.sigma
    areas = basis.cell_areas

    Gamma = np.linalg.solve(result.R, np.eye(6))  # column k = inv(R) @ e_k
    eps_out = np.einsum("ki,icv->kcv", Gamma.T, eps_b)
    sig_out = np.einsum("ki,icv->kcv", Gamma.T, sig_b)
    epsM_out = (
        np.einsum("ki,icv->kcv", Gamma.T, basis.epsilon_mat)
        if basis.epsilon_mat is not None
        else None
    )
    sigM_out = (
        np.einsum("ki,icv->kcv", Gamma.T, basis.sigma_mat)
        if basis.sigma_mat is not None
        else None
    )

    return UnitLoadStrainField(
        epsilon=eps_out,
        sigma=sig_out,
        cell_areas=areas,
        epsilon_mat=epsM_out,
        sigma_mat=sigM_out,
    )
