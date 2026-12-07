"""Geometry ladder: solid -> hollow cyl -> I-beam -> airfoil -> airfoil + web.

Each step adds geometric / topological complexity. We validate against
analytic where available and check qualitative consistency where not.
"""

from __future__ import annotations

import pytest

dolfinx = pytest.importorskip("dolfinx")

import numpy as np

from b3_secfem import (
    IsotropicMaterial,
    OrthotropicMaterial,
    RegionMat,
    SectionInput,
    solve,
)
from b3_secfem.geometry import (
    airfoil_solid,
    hollow_cylinder,
    hollow_ellipse,
    i_beam,
    solid_ellipse,
)


def _built(tmp_path, builder, *args, **kwargs):
    """Build a section with ``geometry`` and write it; returns ``(path, info)``."""
    mesh, info = builder(*args, **kwargs)
    return mesh.write(tmp_path / f"{builder.__name__}.xdmf"), info


# ----------------------------------------------------------------------
# Step 2: hollow circular cylinder (annulus)
# ----------------------------------------------------------------------


def test_hollow_cylinder_axial_bending_torsion(tmp_path):
    """Thin annular ring: K[Fz, Fz] = E A; K[M*, M*] = E I; K[Mz, Mz] = G J."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    R, t = 0.05, 0.005  # mean radius 50 mm, wall 5 mm
    path, info = _built(tmp_path, hollow_cylinder, R, t, n_circ=64, n_rad=4)

    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")

    G = iso.E / (2 * (1 + iso.nu))
    EA = iso.E * info["A"]
    EI = iso.E * info["I"]
    GJ = G * info["J"]

    np.testing.assert_allclose(res.K[2, 2], EA, rtol=2e-2)
    np.testing.assert_allclose(res.K[3, 3], EI, rtol=3e-2)
    np.testing.assert_allclose(res.K[4, 4], EI, rtol=3e-2)
    np.testing.assert_allclose(res.K[5, 5], GJ, rtol=3e-2)


def test_hollow_cylinder_centres(tmp_path):
    """Symmetric annulus: tension and elastic centres at the origin."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    path, _info = _built(tmp_path, hollow_cylinder, 0.05, 0.005, 64, 4)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    np.testing.assert_allclose(res.tension_center, (0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(res.elastic_center, (0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(res.mass_center, (0.0, 0.0), atol=1e-12)


def test_hollow_cylinder_shear(tmp_path):
    """Thin-wall annulus: K[Fx, Fx] approximates G A / 2 (the thin-wall shear factor)."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    path, info = _built(tmp_path, hollow_cylinder, 0.05, 0.005, 64, 4)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    G = iso.E / (2 * (1 + iso.nu))
    K_shear_thin = G * info["A"] / 2.0
    # The Saint-Venant shear stiffness for a thin-wall tube is exactly G A / 2.
    # Mesh discretisation gives ~5 % error on a 64 x 4 mesh.
    np.testing.assert_allclose(res.K[0, 0], K_shear_thin, rtol=8e-2)
    np.testing.assert_allclose(res.K[1, 1], K_shear_thin, rtol=8e-2)


# ----------------------------------------------------------------------
# Step 2b: ellipses (solid + hollow)
# ----------------------------------------------------------------------


def test_solid_ellipse_axial_bending_torsion(tmp_path):
    """Solid ellipse: K[Fz, Fz] = E A; bending matches I_xx, I_yy;
    torsion matches the Saint-Venant exact value
    K[Mz, Mz] = G * pi * a^3 * b^3 / (a^2 + b^2).
    """
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    a, b = 0.06, 0.04
    path, info = _built(tmp_path, solid_ellipse, a, b, n_circ=96, n_rad=12)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")

    G = iso.E / (2 * (1 + iso.nu))
    np.testing.assert_allclose(res.K[2, 2], iso.E * info["A"], rtol=2e-2)
    np.testing.assert_allclose(res.K[3, 3], iso.E * info["I_xx"], rtol=3e-2)
    np.testing.assert_allclose(res.K[4, 4], iso.E * info["I_yy"], rtol=3e-2)
    # Saint-Venant exact for solid ellipse
    np.testing.assert_allclose(res.K[5, 5], G * info["J_solid"], rtol=4e-2)


def test_solid_ellipse_centres(tmp_path):
    """Symmetric ellipse: all three centres at the origin."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    path, _ = _built(tmp_path, solid_ellipse, 0.06, 0.04)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    np.testing.assert_allclose(res.tension_center, (0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(res.elastic_center, (0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(res.mass_center, (0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(res.shear_center, (0.0, 0.0), atol=1e-6)


def test_hollow_ellipse_axial_and_bending(tmp_path):
    """Annular ellipse: K[Fz, Fz] = E A and K[M*,M*] = E I*."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    a, b, t = 0.06, 0.04, 0.005
    path, info = _built(tmp_path, hollow_ellipse, a, b, t, n_circ=64, n_rad=4)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    np.testing.assert_allclose(res.K[2, 2], iso.E * info["A"], rtol=2e-2)
    np.testing.assert_allclose(res.K[3, 3], iso.E * info["I_xx"], rtol=4e-2)
    np.testing.assert_allclose(res.K[4, 4], iso.E * info["I_yy"], rtol=4e-2)
    # Different bending stiffnesses about the two axes (a > b means EI_yy > EI_xx)
    assert res.K[4, 4] > res.K[3, 3]


# ----------------------------------------------------------------------
# Step 3: I-beam
# ----------------------------------------------------------------------


def test_i_beam_axial_and_bending(tmp_path):
    """I-beam K[Fz, Fz] = E A and K[Mx, Mx] = E I_xx within mesh tolerance."""
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    b, h = 0.10, 0.20  # 100 x 200 mm
    t_f, t_w = 0.012, 0.008
    path, info = _built(tmp_path, i_beam, b, h, t_w, t_f)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    np.testing.assert_allclose(res.K[2, 2], iso.E * info["A"], rtol=2e-2)
    np.testing.assert_allclose(res.K[3, 3], iso.E * info["I_xx"], rtol=4e-2)
    np.testing.assert_allclose(res.K[4, 4], iso.E * info["I_yy"], rtol=4e-2)


def test_i_beam_shear_carriers(tmp_path):
    """For an I-beam, strong-axis shear (Fy) is carried by the web and
    weak-axis shear (Fx) by the flanges. The Saint-Venant K[Fy, Fy] is
    well-approximated by G * A_web; K[Fx, Fx] by ~G * A_flanges.

    For this section A_flanges > A_web, so K[Fx, Fx] > K[Fy, Fy].
    """
    iso = IsotropicMaterial(E=210e9, nu=0.3, rho=7850.0)
    b, h = 0.10, 0.20
    t_f, t_w = 0.012, 0.008
    path, _info = _built(tmp_path, i_beam, b, h, t_w, t_f)
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")

    G = iso.E / (2 * (1 + iso.nu))
    A_web = (h - 2 * t_f) * t_w
    A_flanges = 2 * b * t_f
    # Web carries strong-axis shear within ~10% (G*A_web is the standard
    # thin-wall estimate; FE gives a slightly higher value).
    np.testing.assert_allclose(res.K[1, 1], G * A_web, rtol=0.10)
    # Flanges carry weak-axis shear; rough estimate ~G * A_flanges (5/6 of
    # it in the thin-wall limit, but the flanges are sloppier shear
    # carriers than the web due to their geometry — wide tolerance).
    assert 0.5 * G * A_flanges < res.K[0, 0] < G * A_flanges
    # A_flanges > A_web for this section, so weak-axis shear is stiffer.
    assert res.K[0, 0] > res.K[1, 1]


# ----------------------------------------------------------------------
# Step 4: hollow composite airfoil (skin only)
# ----------------------------------------------------------------------


def _glass_ud():
    return OrthotropicMaterial(
        E1=45e9,
        E2=12e9,
        E3=12e9,
        G12=4.5e9,
        G13=4.5e9,
        G23=4.0e9,
        nu12=0.3,
        nu13=0.3,
        nu23=0.4,
        rho=2000.0,
        name="glass_ud",
    )


def _carbon_ud():
    return OrthotropicMaterial(
        E1=140e9,
        E2=10e9,
        E3=10e9,
        G12=5e9,
        G13=5e9,
        G23=3.5e9,
        nu12=0.3,
        nu13=0.3,
        nu23=0.4,
        rho=1600.0,
        name="carbon_ud",
    )


def test_airfoil_solid_isotropic(tmp_path):
    """Solid (filled) NACA0012-like section, isotropic. Used as a
    reference for the hollow composite cases."""
    iso = IsotropicMaterial(E=70e9, nu=0.3, rho=2700.0)
    path, info = _built(
        tmp_path, airfoil_solid, chord=1.0, thickness=0.12, n_chord=32, n_thick=8
    )
    inp = SectionInput(
        mesh_path=path, region_materials={1: RegionMat(material=iso, frame=np.eye(3))}
    )
    res = solve(inp, backend="fenicsx")
    np.testing.assert_allclose(res.K[2, 2], iso.E * info["A"], rtol=2e-2)
    assert res.K[4, 4] > 50.0 * res.K[3, 3]
