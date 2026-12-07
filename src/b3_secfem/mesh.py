"""Mesh I/O for b3_secfem.

dolfinx-side helpers. The neutral reader/writer (winding, tag rule, dolfinx
two-grid files) is :mod:`b3_secfem.mesh_io`; this module only holds what needs a
live dolfinx mesh, plus the thin array writer ``write_quad_xdmf``.

1. ``read_xdmf(path)``: native FEniCSx XDMF reader. Returns the dolfinx
   mesh plus the cell-tags MeshTags that map to ``region_materials``.
2. ``from_gxbeam_vtu(path)``: read a quad mesh produced by gxbeam_section
   (with per-element ``mat_props`` and ``theta`` arrays). Returns a
   dolfinx mesh plus per-cell numpy arrays suitable for the per-cell
   ``SectionInput`` path.

dolfinx is imported lazily so the rest of the package can be tested
without a working FEniCSx install.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .mesh_io import TAG_KEY


def read_xdmf(path: str | Path, comm=None) -> tuple[Any, Any]:
    """Read an XDMF mesh file produced by meshio or another dolfinx run.

    Returns (mesh, cell_tags). cell_tags may be None if the file does
    not carry tags.
    """
    from dolfinx import io
    from mpi4py import MPI

    if comm is None:
        comm = MPI.COMM_WORLD
    with io.XDMFFile(comm, str(path), "r") as xf:
        # dolfinx names its grid "mesh"; meshio names it "Grid". The docstring
        # has always claimed both are readable, but only the dolfinx name was
        # ever tried, so a meshio-written file failed with a bare
        # "<Grid> with name 'mesh' not found".
        mesh = None
        for grid in ("mesh", "Grid"):
            try:
                mesh = xf.read_mesh(name=grid)
                break
            except (RuntimeError, KeyError):
                continue
        if mesh is None:
            msg = f"no readable <Grid> (tried 'mesh', 'Grid') in {path}"
            raise RuntimeError(msg)
        mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim)
        cell_tags = None
        try:
            cell_tags = xf.read_meshtags(mesh, name=TAG_KEY)
        except (RuntimeError, KeyError):
            cell_tags = None
    if cell_tags is None:
        cell_tags = _cell_tags_via_meshio(path, mesh)
    return mesh, cell_tags


def _cell_tags_via_meshio(path: str | Path, mesh: Any):
    """Recover cell tags from a meshio-written XDMF.

    dolfinx stores tags as a second ``<Grid>``; meshio stores them as an
    ``<Attribute>`` inside the single grid, which ``read_meshtags`` cannot see.
    So the geometry is read by dolfinx and the tags by meshio.

    The two disagree on cell order — ``read_mesh`` permutes — so the file-order
    tags are gathered through ``topology.original_cell_index``. Skipping that
    step attaches materials to the wrong cells, silently.
    """
    try:
        import numpy as _np
        from dolfinx.mesh import meshtags
    except ImportError:
        return None

    from .mesh_io import read_section_mesh

    values = read_section_mesh(path).cell_tags
    if values is None:
        return None

    dim = mesh.topology.dim
    n = mesh.topology.index_map(dim).size_local
    perm = mesh.topology.original_cell_index[:n]
    ordered = values[perm]
    mesh.topology.create_connectivity(dim, dim)
    mt = meshtags(mesh, dim, _np.arange(n, dtype=_np.int32), ordered)
    mt.name = TAG_KEY
    return mt


def write_xdmf(
    path: str | Path,
    mesh: Any,
    cell_tags: Any | None = None,
) -> None:
    """Write a dolfinx mesh (and optional cell tags) to XDMF."""
    from dolfinx import io

    with io.XDMFFile(mesh.comm, str(path), "w") as xf:
        xf.write_mesh(mesh)
        if cell_tags is not None:
            xf.write_meshtags(cell_tags, mesh.geometry)


def write_quad_xdmf(
    path: str | Path,
    coords: np.ndarray,
    quads: np.ndarray,
    cell_tags: np.ndarray | None = None,
) -> np.ndarray:
    """Write a quad mesh straight from arrays — no FEM backend required.

    ``write_xdmf`` needs a live dolfinx mesh, which makes producing an input
    file require the very backend the file is meant to feed. This writes the
    same XDMF through meshio, so a caller can mesh a section without dolfinx
    installed and hand the result to either backend: the fenicsx path reads it
    with ``read_xdmf`` (which already accepts meshio-written files) and the
    mfem path reads it with meshio directly.

    Cells are written in **input order**. That matters: ``dmesh.create_mesh``
    permutes cells internally, so a dolfinx round-trip has to gather tags
    through ``topology.original_cell_index`` or materials land on the wrong
    cells. Writing in input order removes that failure mode rather than
    handling it.

    Winding is corrected (:func:`b3_secfem.mesh_io.orient_ccw`, the package's one
    shoelace) and the corrected connectivity is returned.
    """
    from .mesh_io import SectionMesh, orient_ccw, write_section_mesh

    coords = np.asarray(coords, dtype=np.float64)
    cells, _flip = orient_ccw(coords, np.asarray(quads))
    tags = None if cell_tags is None else np.asarray(cell_tags, dtype=np.int32)
    write_section_mesh(path, SectionMesh(coords[:, :2], cells, "quad", tags, {}, None))
    return cells


def solver_cell_tags(result: Any, mesh_path: str | Path) -> np.ndarray:
    """Per-cell tags in the SOLVER's cell order, for either backend.

    Callers index recovered strain/stress arrays with these, so file order is
    not good enough: the fenicsx reader permutes cells, the mfem loader does
    not. Getting this wrong pairs each cell's strain with another cell's
    material and allowables, with nothing to show for it in the output.
    """
    backend = getattr(result, "backend", "fenicsx")

    if backend == "mfem":
        # the mfem loader keeps file cell order, so file order IS solver order
        from .mesh_io import read_section_mesh

        tags = read_section_mesh(mesh_path).cell_tags
        if tags is None:
            msg = f"no cell tags found in {mesh_path}"
            raise ValueError(msg)
        return tags.astype(int)

    _, cell_tags = read_xdmf(mesh_path)
    if cell_tags is None:
        msg = f"no cell tags found in {mesh_path}"
        raise ValueError(msg)
    return np.asarray(cell_tags.values).astype(int)


def cell_centroids(mesh: Any) -> np.ndarray:
    """Per-cell centroids, in the mesh's own cell order, for either backend.

    Returns ``(n_cells, 2)``. Callers pair these with per-cell result arrays
    (strains, stresses, tags), so the ordering must be the solver's own — not
    the file order. Both branches below read the solver's mesh directly, which
    is what makes that true.
    """
    kind = f"{type(mesh).__module__}.{type(mesh).__name__}"

    if "dolfinx" in kind:
        import numpy as _np
        from dolfinx.mesh import compute_midpoints

        dim = mesh.topology.dim
        n = mesh.topology.index_map(dim).size_local
        return _np.asarray(
            compute_midpoints(mesh, dim, _np.arange(n, dtype=_np.int32))
        )[:, :2]

    if "mfem" in kind:
        import numpy as _np

        n = mesh.GetNE()
        verts = _np.asarray(mesh.GetVertexArray())
        out = _np.zeros((n, 2), dtype=float)
        for e in range(n):
            vids = mesh.GetElementVertices(e)
            out[e] = verts[list(vids), :2].mean(axis=0)
        return out

    msg = f"cannot compute centroids for mesh of type {kind!r}"
    raise TypeError(msg)


def from_gxbeam_vtu(path: str | Path) -> dict[str, Any]:
    """Ingest a gxbeam_section quad mesh from a VTU file.

    Returns a dict::

        {
            "mesh":          dolfinx.mesh.Mesh    # 2D quad mesh
            "n_cells":       int
            "mat_props":     np.ndarray (n_cells, 10) or None
            "theta":         np.ndarray (n_cells,)   or None     [rad]
        }

    gxbeam stores per-element material properties (10 floats) and ply angle
    (theta, radians). Quad winding must be CCW when viewed from +z; we
    validate and flip if necessary.
    """
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    from .mesh_io import read_section_mesh

    loaded = read_section_mesh(path)  # counter-clockwise cells, file order
    if loaded.cell_type != "quad":
        raise ValueError(
            f"{path}: the dolfinx path takes an all-quad mesh, got {loaded.cell_type} cells "
            "(mixed tri + quad sections: backend='secfempp')"
        )
    n_cells = loaded.cells.shape[0]

    # Convert CCW (BL, BR, TR, TL) -> dolfinx 0.10 tensor-product ordering
    # (BL, TL, BR, TR) by the permutation [0, 3, 1, 2].
    quads_dolfinx = loaded.cells[:, [0, 3, 1, 2]]

    domain = _ufl_quad_domain()
    dolfinx_mesh = dmesh.create_mesh(
        MPI.COMM_WORLD, quads_dolfinx, domain, loaded.points
    )

    return {
        "mesh": dolfinx_mesh,
        "n_cells": n_cells,
        "mat_props": _cell_array(loaded.cell_data, "mat_props", n_cells, 10),
        "theta": _cell_array(loaded.cell_data, "theta", n_cells, None),
    }


def _ufl_quad_domain():
    """UFL domain spec for a 2D quadrilateral mesh, geometry dim 2."""
    import basix.ufl
    import ufl

    e = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    return ufl.Mesh(e)


def _cell_array(
    cell_data: dict, key: str, n_cells: int, expected_cols: int | None
) -> np.ndarray | None:
    """Per-cell array from ``SectionMesh.cell_data``; None if the key is absent."""
    if key not in cell_data:
        return None
    arr = np.asarray(cell_data[key])
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.shape[0] != n_cells:
        msg = f"{key}: expected {n_cells} rows, got {arr.shape[0]}"
        raise ValueError(msg)
    if expected_cols is not None and arr.ndim == 2 and arr.shape[1] != expected_cols:
        msg = f"{key}: expected {expected_cols} cols, got {arr.shape[1]}"
        raise ValueError(msg)
    return arr
