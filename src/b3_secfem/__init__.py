"""b3_secfem — composite cross-section property solver.

Backends, selected explicitly per call ``solve(inp, backend=...)`` (required; no environment switch):
- "fenicsx": dolfinx + UFL + PETSc (full featured, the original implementation)
- "mfem": PyMFEM serial (mfem.ser) — independent numeric engine for cross-validation
- "secfempp": the secfempp package (pybind module)

Pure-numpy surface (no FEM import required):
    IsotropicMaterial, OrthotropicMaterial, Material
    RegionMat, SectionInput, SectionResult   (ply frames are vectors: RegionMat.frame, SectionInput.per_cell_frame)
    materials_from_b3_mat
    write_quad_xdmf

Backend-aware helpers (import on use; no extra FEM install if payload already present):
    cell_centroids, solver_cell_tags

Backend-dependent surface (import on use; only the chosen backend's deps are required at runtime):
    solve, recover_strains, recover_unit_load_strains,
    StrainField, UnitLoadStrainField
    read_xdmf, write_xdmf, from_gxbeam_vtu
    to_gxbeam_order, from_gxbeam_order, to_anba_order
"""

from importlib.metadata import version as _dist_version

from .adapters import (
    anba_angles,
    anba_frame,
    anba_to_secfem_input,
    gxbeam_frame,
    secfem_to_anba_input,
)
from .config import RegionMat, SectionInput, materials_from_b3_mat
from .materials import IsotropicMaterial, Material, OrthotropicMaterial
from .post import from_gxbeam_order, to_anba_order, to_gxbeam_order
from .recovery import StrainField, UnitLoadStrainField, assemble_resultants_from_sigma
from .result import SectionResult


def solve(inp, backend: str):
    """Run the 6-unit-load Saint-Venant solve.

    Parameters
    ----------
    inp : SectionInput
        Input specification (mesh + materials).
    backend : str
        Required: "secfempp", "fenicsx" or "mfem". There is no default and no environment switch.
    """
    from .solver import solve as _solve

    if backend == "secfempp":
        return _solve_cpp(inp)
    if backend not in ("fenicsx", "mfem"):
        raise ValueError(
            f"b3_secfem.solve: backend={backend!r} not in ('secfempp', 'fenicsx', 'mfem')"
        )
    return _solve(inp.model_copy(update={"backend": backend}))


def _solve_cpp(inp):
    """solve() via the secfempp module (zero-copy numpy in/out); recovery is done in the same call.

    Recovery stays fused here (C++, one pass; plan 4.2, R18); the post band reads it through
    :mod:`b3_post.recovery` (``unit_load_fields`` / ``recover``), never by re-solving.
    """
    import meshio
    import numpy as np

    from .recovery import UnitLoadStrainField
    from .result import SectionResult

    try:
        import secfempp as sf
    except ImportError as e:  # environment dependent
        raise ImportError(
            "b3_secfem backend='secfempp' needs the package secfempp, which is not installed"
        ) from e
    m = meshio.read(str(inp.mesh_path))
    # secfempp is a quad (Q2) code: a triangle enters as a degenerate quad [a, b, c, c] (same element the playbook's
    # secfempp section / sections commands use for prepared b3_sec2dpp sections). Mixed tri3 + quad4 sections: the meshio blocks are
    # the file's consecutive same-type runs, so concatenating them in block order keeps the file cell order and the
    # per-cell material / frame arrays stay aligned. Any other cell type is an error (no block is ever skipped).
    blocks = []
    for cb in m.cells:
        d = np.asarray(cb.data, dtype=np.int64)
        if cb.type == "quad":
            blocks.append(d)
        elif cb.type == "triangle":
            blocks.append(np.column_stack([d, d[:, 2]]))
        else:
            raise ValueError(
                f"backend='secfempp': {inp.mesh_path} has a {cb.type!r} cell block ({len(d)} cells); only "
                "triangle and quad cells are supported"
            )
    if not blocks:
        raise ValueError(
            f"backend='secfempp': {inp.mesh_path} has no quad or triangle cells"
        )
    quads = np.concatenate(blocks)
    pts = m.points[:, :2]
    if inp.degree != 2:
        raise ValueError("backend='secfempp' implements degree=2 (Q2) only")
    # secfempp spec v3: canonical matdb (one entry per distinct card) + per-region frame vectors (columns e1, e2, e3)
    from b3_mat import matdb_json as mj

    mats: dict[str, dict] = {}
    names: dict[str, str] = {}

    def _card(mt) -> str:
        key = repr((mt.rho, sorted(mt.stiffness().items())))
        if key not in names:
            name = f"{mt.name or 'm'}_{len(mats) + 1}"
            mats[name] = {
                "id": len(mats) + 1,
                "rho": float(mt.rho),
                "stiffness": mt.stiffness(),
            }
            names[key] = name
        return names[key]

    def _region(mt, frame) -> dict:
        f = np.asarray(frame, float)
        return {
            "material": _card(mt),
            "e1": f[:, 0].tolist(),
            "e2": f[:, 1].tolist(),
            "e3": f[:, 2].tolist(),
        }

    if inp.per_cell_material is not None:  # one region per cell
        n = len(inp.per_cell_material)
        regions = {
            str(k + 1): _region(mt, inp.per_cell_frame[k])
            for k, mt in enumerate(inp.per_cell_material)
        }
        tags = np.arange(1, n + 1, dtype=np.int32)
    else:
        tags = None
        for (
            v
        ) in m.cell_data.values():  # one array per block, block order = file cell order
            tags = np.concatenate([np.asarray(b, dtype=np.int32).ravel() for b in v])
            break
        if tags is None:
            raise ValueError(
                f"backend='secfempp': {inp.mesh_path} has no cell tag array for the region materials "
                "(no single-region default)"
            )
        regions = {
            str(t): _region(r.material, r.frame)
            for t, r in inp.region_materials.items()
        }
    r = sf.solve_arrays(pts, quads, tags, mj.document(mats), regions)
    ul = UnitLoadStrainField(
        epsilon=r["epsilon"],
        sigma=r["sigma"],
        cell_areas=r["cell_areas"],
        epsilon_mat=r["epsilon_mat"],
        sigma_mat=r["sigma_mat"],
        epsilon_xy=r["epsilon_xy"],
        sigma_xy=r["sigma_xy"],
    )
    K = r["K"]
    return SectionResult(
        K=K,
        M=r["M"],
        S=np.linalg.inv(K),
        R=r["R"],
        backend="secfempp",
        shear_center=tuple(r["shear_center"]),
        tension_center=tuple(r["tension_center"]),
        mass_center=tuple(r["mass_center"]),
        K_section_xy=r["K_section_xy"],
        unit_load=ul,
        oci=np.arange(len(quads)),
    )


def recover_strains(result):
    """Recover per-cell Voigt strain / stress for the 6 kinematic basis fields."""
    from .recovery import recover_strains as _rec

    return _rec(result)


def recover_unit_load_strains(result):
    """Recover per-cell Voigt strain / stress for the 6 applied unit load cases [Fx, Fy, Fz, Mx, My, Mz]."""
    from .recovery import recover_unit_load_strains as _rec

    return _rec(result)


def read_xdmf(path, comm=None):
    from .mesh import read_xdmf as _r

    return _r(path, comm)


def write_xdmf(path, mesh, cell_tags=None):
    from .mesh import write_xdmf as _w

    return _w(path, mesh, cell_tags)


def write_quad_xdmf(path, coords, quads, cell_tags=None):
    """Write a quad mesh from arrays (meshio; no FEM backend required)."""
    from .mesh import write_quad_xdmf as _w

    return _w(path, coords, quads, cell_tags=cell_tags)


def cell_centroids(mesh):
    """Per-cell centroids in the mesh's own cell order (backend-aware)."""
    from .mesh import cell_centroids as _c

    return _c(mesh)


def solver_cell_tags(result, mesh_path):
    """Per-cell tags in the solver's cell order (backend-aware)."""
    from .mesh import solver_cell_tags as _s

    return _s(result, mesh_path)


def from_gxbeam_vtu(path):
    from .mesh import from_gxbeam_vtu as _f

    return _f(path)


def plot_section(inp, res, out_path, **kwargs):
    """Render mesh + centres (tension, mass, shear) + neutral axes; see viz.plot_section."""
    from .viz import plot_section as _ps

    return _ps(inp, res, out_path, **kwargs)


def plot_warping(res, mode, out_path, **kwargs):
    """Render the section deformed under one unit-load mode; see viz.plot_warping."""
    from .viz import plot_warping as _pw

    return _pw(res, mode, out_path, **kwargs)


def plot_unit_load_fields(res, fields, out_path, **kwargs):
    """2×3 grid of recovered unit-load stress/strain; see viz.plot_unit_load_fields."""
    from .viz import plot_unit_load_fields as _pf

    return _pf(res, fields, out_path, **kwargs)


def prepare_env(*, threads: int = 1, cache_home=None):
    """Pin BLAS/OpenMP and share FFCx cache; see :mod:`b3_secfem.warm`."""
    from .warm import prepare_env as _pe

    return _pe(threads=threads, cache_home=cache_home)


def warm_up(**kwargs):
    """Dummy fenicsx solve to pay FFCx JIT once per process; see :mod:`b3_secfem.warm`."""
    from .warm import warm_up as _wu

    return _wu(**kwargs)


__version__ = _dist_version("b3_secfem")

__all__ = [
    "__version__",
    "anba_angles",
    "anba_frame",
    "anba_to_secfem_input",
    "assemble_resultants_from_sigma",
    "from_gxbeam_order",
    "IsotropicMaterial",
    "Material",
    "OrthotropicMaterial",
    "RegionMat",
    "SectionInput",
    "SectionResult",
    "cell_centroids",
    "from_gxbeam_vtu",
    "materials_from_b3_mat",
    "plot_section",
    "plot_unit_load_fields",
    "plot_warping",
    "prepare_env",
    "read_xdmf",
    "recover_strains",
    "recover_unit_load_strains",
    "gxbeam_frame",
    "secfem_to_anba_input",
    "solve",
    "solver_cell_tags",
    "StrainField",
    "UnitLoadStrainField",
    "to_anba_order",
    "to_gxbeam_order",
    "warm_up",
    "write_quad_xdmf",
    "write_xdmf",
]
