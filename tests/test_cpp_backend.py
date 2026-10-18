"""backend='cpp' (secfempp pybind module) vs fenicsx on off-axis / coupled / per-cell sections."""
import numpy as np
import pytest

pytest.importorskip("secfempp")
pytest.importorskip("dolfinx")

from b3_secfem import SectionInput, recover_unit_load_strains, solve, write_quad_xdmf
from b3_secfem.config import RegionMat
from b3_secfem.materials import IsotropicMaterial, OrthotropicMaterial

CARBON = OrthotropicMaterial(E1=139e9, E2=9.8e9, E3=9.8e9, G12=4.3e9, G13=4.3e9, G23=3.5e9,
                             nu12=0.28, nu13=0.28, nu23=0.4, rho=1516, name="carbon")
FOAM = IsotropicMaterial(E=9.1e7, nu=0.49, rho=100, name="foam")


def _box(path, nx=16, ny=3):
    """Thick-walled rectangle tube as a structured quad ring (closed section), tags by layer."""
    xs, ys = np.linspace(-0.5, 0.5, nx + 1), np.linspace(-0.3, 0.3, nx + 1)
    pts, idx = [], {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            idx[i, j] = len(pts); pts.append((x, y))
    quads, tags = [], []
    for j in range(nx):
        for i in range(nx):
            ring = min(i, j, nx - 1 - i, nx - 1 - j)
            if ring >= ny:
                continue
            quads.append([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]]); tags.append(ring + 1)
    write_quad_xdmf(str(path), np.array(pts), np.array(quads), cell_tags=np.array(tags, np.int32))
    return len(quads)


_C9 = pytest.mark.xfail(strict=True, reason=(
    "C9 (pre-existing, not fixed): secfempp and fenicsx disagree when alpha_deg is not 0/90 (K rel 1e-4..1e-2; "
    "beta-only and alpha in {0, 90} agree to 1e-13). Same numbers with the B6 secfempp module. The region test failed "
    "in B6 too; the per-cell test passed in B6 only because B3_BACKEND=cpp made its reference cpp as well."))


@_C9
@pytest.mark.parametrize("angles", [(7.3, -82.0, 33.0), (45.0, 45.0, 45.0)])
def test_region_mode_matches_fenicsx(tmp_path, angles):
    n = _box(tmp_path / "s.xdmf")
    regs = {k + 1: RegionMat(material=CARBON if k != 1 else FOAM, beta_deg=17.0 * k, alpha_deg=a)
            for k, a in enumerate(angles)}
    inp = SectionInput(mesh_path=tmp_path / "s.xdmf", region_materials=regs, linear_solver="lu")
    ref, cpp = solve(inp, backend="fenicsx"), solve(inp, backend="cpp")
    assert cpp.backend == "cpp"
    assert np.abs(cpp.K - ref.K).max() / np.abs(ref.K).max() < 1e-8
    assert np.abs(cpp.M - ref.M).max() / np.abs(ref.M).max() < 1e-10
    for c in ("shear_center", "tension_center", "mass_center"):
        assert np.allclose(getattr(cpp, c), getattr(ref, c), atol=1e-9)
    ul_ref, ul_cpp = recover_unit_load_strains(ref), recover_unit_load_strains(cpp)
    oci = np.asarray(ref.mesh.topology.original_cell_index)
    inv = np.empty_like(oci); inv[oci] = np.arange(oci.size)
    e_ref = ul_ref.epsilon[:, inv]
    assert np.abs(ul_cpp.epsilon - e_ref).max() / np.abs(e_ref).max() < 1e-6
    assert ul_cpp.epsilon.shape == (6, n, 6)


@_C9
def test_per_cell_mode_matches_fenicsx(tmp_path):
    n = _box(tmp_path / "s.xdmf")
    rng = np.random.default_rng(3)
    mats = [CARBON if rng.random() < 0.7 else FOAM for _ in range(n)]
    kw = dict(per_cell_material=mats, per_cell_beta_deg=rng.uniform(-90, 90, n),
              per_cell_alpha_deg=rng.uniform(-90, 90, n), linear_solver="lu")
    inp = SectionInput(mesh_path=tmp_path / "s.xdmf", **kw)
    ref, cpp = solve(inp, backend="fenicsx"), solve(inp, backend="cpp")
    assert np.abs(cpp.K - ref.K).max() / np.abs(ref.K).max() < 1e-8


def test_environment_is_ignored(tmp_path, monkeypatch):
    """F27: B3_BACKEND is not read; the backend is a required argument."""
    _box(tmp_path / "s.xdmf")
    inp = SectionInput(mesh_path=tmp_path / "s.xdmf", region_materials={k: RegionMat(material=CARBON) for k in (1, 2, 3)})
    monkeypatch.setenv("B3_BACKEND", "cpp")
    with pytest.raises(TypeError):
        solve(inp)
    assert solve(inp, backend="fenicsx").backend == "fenicsx"
