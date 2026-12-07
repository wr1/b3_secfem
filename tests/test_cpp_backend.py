"""backend='secfempp' (secfempp pybind module) vs fenicsx on off-axis / coupled / per-cell sections."""

from b3_secfem.adapters import anba_frame
import numpy as np
import pytest

pytest.importorskip("secfempp")
pytest.importorskip("dolfinx")

from b3_secfem import SectionInput, recover_unit_load_strains, solve, write_quad_xdmf
from b3_secfem.config import RegionMat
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


def _box(path, nx=16, ny=3):
    """Thick-walled rectangle tube as a structured quad ring (closed section), tags by layer."""
    xs, ys = np.linspace(-0.5, 0.5, nx + 1), np.linspace(-0.3, 0.3, nx + 1)
    pts, idx = [], {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            idx[i, j] = len(pts)
            pts.append((x, y))
    quads, tags = [], []
    for j in range(nx):
        for i in range(nx):
            ring = min(i, j, nx - 1 - i, nx - 1 - j)
            if ring >= ny:
                continue
            quads.append([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]])
            tags.append(ring + 1)
    write_quad_xdmf(
        str(path), np.array(pts), np.array(quads), cell_tags=np.array(tags, np.int32)
    )
    return len(quads)


@pytest.mark.parametrize("angles", [(7.3, -82.0, 33.0), (45.0, 45.0, 45.0)])
def test_region_mode_matches_fenicsx(tmp_path, angles):
    n = _box(tmp_path / "s.xdmf")
    regs = {
        k + 1: RegionMat(
            material=CARBON if k != 1 else FOAM, frame=anba_frame(a, 17.0 * k)
        )
        for k, a in enumerate(angles)
    }
    inp = SectionInput(
        mesh_path=tmp_path / "s.xdmf", region_materials=regs, linear_solver="lu"
    )
    ref, cpp = solve(inp, backend="fenicsx"), solve(inp, backend="secfempp")
    assert cpp.backend == "secfempp"
    assert np.abs(cpp.K - ref.K).max() / np.abs(ref.K).max() < 1e-8
    assert np.abs(cpp.M - ref.M).max() / np.abs(ref.M).max() < 1e-10
    for c in ("shear_center", "tension_center", "mass_center"):
        assert np.allclose(getattr(cpp, c), getattr(ref, c), atol=1e-9)
    ul_ref, ul_cpp = recover_unit_load_strains(ref), recover_unit_load_strains(cpp)
    oci = np.asarray(ref.mesh.topology.original_cell_index)
    inv = np.empty_like(oci)
    inv[oci] = np.arange(oci.size)
    e_ref = ul_ref.epsilon[:, inv]
    assert np.abs(ul_cpp.epsilon - e_ref).max() / np.abs(e_ref).max() < 1e-6
    assert ul_cpp.epsilon.shape == (6, n, 6)


def test_per_cell_mode_matches_fenicsx(tmp_path):
    n = _box(tmp_path / "s.xdmf")
    rng = np.random.default_rng(3)
    mats = [CARBON if rng.random() < 0.7 else FOAM for _ in range(n)]
    beta, alpha = rng.uniform(-90, 90, n), rng.uniform(-90, 90, n)
    kw = dict(
        per_cell_material=mats,
        per_cell_frame=np.stack([anba_frame(a, b) for b, a in zip(beta, alpha)]),
        linear_solver="lu",
    )
    inp = SectionInput(mesh_path=tmp_path / "s.xdmf", **kw)
    ref, cpp = solve(inp, backend="fenicsx"), solve(inp, backend="secfempp")
    assert np.abs(cpp.K - ref.K).max() / np.abs(ref.K).max() < 1e-8


def test_backend_is_required(tmp_path):
    """F27: the backend is a required argument (no environment read)."""
    _box(tmp_path / "s.xdmf")
    inp = SectionInput(
        mesh_path=tmp_path / "s.xdmf",
        region_materials={
            k: RegionMat(material=CARBON, frame=np.eye(3)) for k in (1, 2, 3)
        },
    )
    with pytest.raises(TypeError):
        solve(inp)
    assert solve(inp, backend="fenicsx").backend == "fenicsx"


@pytest.mark.parametrize("backend", ["fenicsx", "secfempp"])
@pytest.mark.parametrize("angles", [(0.0, 30.0), (17.0, 45.0), (-60.0, -20.0)])
def test_extension_shear_coupling_closed_form(tmp_path, backend, angles):
    """C9: homogeneous section of one rotated orthotropic material. Uniform axial stress is the exact Saint-Venant
    extension solution, so the beam compliance column of the axial force is the material compliance: S_zz A = s33,
    S_xz A = s13, S_yz A = s23 (engineering shear). Before the fix fenicsx missed s13/s23 for an off-axis frame."""
    import meshio
    from b3_mat.matdb_json import rotate

    _box(tmp_path / "s.xdmf")
    b, a = angles
    inp = SectionInput(
        mesh_path=tmp_path / "s.xdmf",
        linear_solver="lu",
        region_materials={
            k: RegionMat(material=CARBON, frame=anba_frame(a, b)) for k in (1, 2, 3)
        },
    )
    S = np.linalg.inv(solve(inp, backend=backend).K)
    m = meshio.read(str(tmp_path / "s.xdmf"))
    P, Q = m.points[:, :2], m.cells_dict["quad"]
    A = sum(
        0.5 * np.sum(P[q, 0] * np.roll(P[q, 1], -1) - np.roll(P[q, 0], -1) * P[q, 1])
        for q in Q
    )
    s = np.linalg.inv(rotate(CARBON.C_local(), anba_frame(a, b)))
    assert np.isclose(S[2, 2] * A, s[2, 2], rtol=1e-9)
    assert np.isclose(S[0, 2] * A, s[4, 2], rtol=1e-8, atol=1e-9 * s[2, 2])
    assert np.isclose(S[1, 2] * A, s[3, 2], rtol=1e-8, atol=1e-9 * s[2, 2])
