"""backend='secfempp' on mixed tri3 + quad4 sections: one (m, 4) array in file cell order (triangles as [a, b, c, c])."""

import numpy as np
import pytest
import pyvista as pv

pytest.importorskip("secfempp")

from b3_secfem import SectionInput, solve
from b3_secfem.adapters import anba_frame
from b3_secfem.materials import IsotropicMaterial, OrthotropicMaterial

CARBON = OrthotropicMaterial(
    E1=139e9,
    E2=9.8e9,
    E3=9.8e9,
    G12=4.3e9,
    G13=4.3e9,
    G23=3.5e9,
    nu12=0.28,
    nu13=0.28,
    nu23=0.4,
    rho=1516,
    name="carbon",
)
FOAM = IsotropicMaterial(E=9.1e7, nu=0.49, rho=100, name="foam")


def box_cells(nx=16, ny=3, split=()):
    """Thick-walled rectangular tube of quads; the quads whose index is in ``split`` become two triangles."""
    xs, ys = np.linspace(-0.5, 0.5, nx + 1), np.linspace(-0.3, 0.3, nx + 1)
    idx = {(i, j): j * (nx + 1) + i for j in range(nx + 1) for i in range(nx + 1)}
    pts = np.array([(x, y) for y in ys for x in xs])
    cells, k = [], 0
    for j in range(nx):
        for i in range(nx):
            if min(i, j, nx - 1 - i, nx - 1 - j) >= ny:
                continue
            q = [idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]]
            if split == "all" or k in split:
                cells += [(q[0], q[1], q[2], k), (q[0], q[2], q[3], k)]
            else:
                cells.append((*q, k))
            k += 1
    return pts, cells


def write(path, pts, cells):
    flat, types = [], []
    for c in cells:
        nodes = c[:-1]
        flat += [len(nodes), *nodes]
        types.append(pv.CellType.QUAD if len(nodes) == 4 else pv.CellType.TRIANGLE)
    g = pv.UnstructuredGrid(
        np.asarray(flat, np.int64),
        np.asarray(types, np.uint8),
        np.column_stack([pts, np.zeros(len(pts))]),
    )
    g.save(str(path))


def run(path, cells, seed=3):
    rng = np.random.default_rng(seed)
    n_src = max(c[-1] for c in cells) + 1
    mat = [CARBON if rng.random() < 0.7 else FOAM for _ in range(n_src)]
    beta, alpha = rng.uniform(-90, 90, n_src), rng.uniform(-90, 90, n_src)
    src = [
        c[-1] for c in cells
    ]  # a split quad's two triangles carry its material / frame
    inp = SectionInput(
        mesh_path=path,
        degree=2,
        per_cell_material=[mat[s] for s in src],
        per_cell_frame=np.stack([anba_frame(alpha[s], beta[s]) for s in src]),
    )
    return solve(inp, backend="secfempp")


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def test_mixed_cell_order_kept(tmp_path):
    """Interleaved tri / quad runs; a permutation of the cells (with their arrays) gives the same K and M."""
    pts, cells = box_cells(split=set(range(0, 200, 3)))
    write(tmp_path / "a.vtu", pts, cells)
    perm = np.random.default_rng(7).permutation(len(cells))
    cp = [cells[i] for i in perm]
    write(tmp_path / "b.vtu", pts, cp)
    ra, rb = run(tmp_path / "a.vtu", cells), run(tmp_path / "b.vtu", cp)
    assert rel(ra.K, rb.K) < 1e-10 and rel(ra.M, rb.M) < 1e-12


def test_mixed_vs_quad_vs_tri(tmp_path):
    """Q2 degenerate-quad triangles: mixed sits between the all-quad and all-triangle solves (same material map)."""
    pts, cq = box_cells()
    _, cm = box_cells(split=set(range(0, 200, 2)))
    _, ct = box_cells(split="all")
    for nm, c in (("q", cq), ("m", cm), ("t", ct)):
        write(tmp_path / f"{nm}.vtu", pts, c)
    K = {
        nm: run(tmp_path / f"{nm}.vtu", c).K
        for nm, c in (("q", cq), ("m", cm), ("t", ct))
    }
    M = {
        nm: run(tmp_path / f"{nm}.vtu", c).M
        for nm, c in (("q", cq), ("m", cm), ("t", ct))
    }
    assert (
        rel(M["m"], M["q"]) < 1e-10 and rel(M["t"], M["q"]) < 1e-10
    )  # mass is exact for every element
    assert rel(K["m"], K["q"]) < 2e-2 and rel(K["t"], K["q"]) < 2e-2


def test_unknown_cell_block_raises(tmp_path):
    pts, cells = box_cells()
    write(tmp_path / "a.vtu", pts, cells)
    g = pv.read(tmp_path / "a.vtu")
    lines = pv.UnstructuredGrid(
        np.array([2, 0, 1], np.int64), np.array([pv.CellType.LINE], np.uint8), g.points
    )
    g2 = g.merge(lines, merge_points=False)
    g2.save(str(tmp_path / "b.vtu"))
    with pytest.raises(ValueError, match="'line' cell block"):
        run(tmp_path / "b.vtu", cells + [(0, 1, -1)])
