"""Convention maps between secfem (ply frame vectors), ANBA and gxbeam.

secfem places a card by its ply frame: columns e1, e2, e3 in section coordinates (see ``RegionMat``). ANBA and
gxbeam are external tools whose inputs are angles; the angle conventions live here and only here:

- ANBA ``(fiber, plane)``: frame = Rz(plane) Ry(fiber) (ANBA ``transformation_matrix(plane, fiber)`` with
  ``sn = -sin`` is the stress bond matrix of that frame). The card is not rewritten.
- gxbeam per-element ``theta``: the out-of-plane fibre tilt, frame = Ry(theta).

SONATA drop-in: take the card and ``(fiber, plane)`` ANBA would get, then ``anba_to_secfem_input``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import as_frame
from .materials import Material, OrthotropicMaterial
from .post import from_gxbeam_order, to_anba_order, to_gxbeam_order

__all__ = [
    "AnbaPlacement",
    "SecfemPlacement",
    "anba_angles",
    "anba_frame",
    "anba_to_secfem_input",
    "gxbeam_frame",
    "secfem_to_anba_input",
    "swap23",
    "from_gxbeam_order",
    "to_anba_order",
    "to_gxbeam_order",
]


@dataclass(frozen=True)
class AnbaPlacement:
    """Card + ANBA (fiber, plane) for one region."""

    material: Material
    fiber_deg: float
    plane_deg: float


@dataclass(frozen=True)
class SecfemPlacement:
    """Card + secfem ply frame (columns e1, e2, e3) for one region."""

    material: Material
    frame: np.ndarray


def _rz(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def anba_frame(fiber_deg: float, plane_deg: float) -> np.ndarray:
    """ANBA ``(fiber, plane)`` -> secfem ply frame (columns e1, e2, e3): Rz(plane) Ry(fiber)."""
    return as_frame(_rz(plane_deg) @ _ry(fiber_deg), "anba_frame")


def anba_angles(frame: np.ndarray) -> tuple[float, float]:
    """secfem ply frame -> ANBA ``(fiber, plane)`` [deg]; the inverse of :func:`anba_frame`.

    ANBA's two angles reach only frames whose e2 lies in the section plane; any other frame raises (no projection).
    """
    f = as_frame(frame, "anba_angles")
    e1, e2 = f[:, 0], f[:, 1]
    if abs(e2[2]) > 1e-9:
        raise ValueError(
            f"anba_angles: e2 = {e2.tolist()} has an out-of-plane component; not an ANBA (fiber, plane) frame"
        )
    plane = np.degrees(np.arctan2(-e2[0], e2[1]))
    eb = np.array([e2[1], -e2[0]])
    fiber = np.degrees(np.arctan2(-e1[2], e1[:2] @ eb))
    return float(fiber), float(plane)


def gxbeam_frame(theta_rad: float) -> np.ndarray:
    """gxbeam per-element ``theta`` (out-of-plane fibre tilt) -> secfem ply frame Ry(theta)."""
    return as_frame(_ry(np.degrees(theta_rad)), "gxbeam_frame")


def swap23(mat: OrthotropicMaterial) -> OrthotropicMaterial:
    """Relabel principal 2 ↔ 3 (including G and major Poisson)."""
    nu32 = mat.nu23 * mat.E3 / mat.E2
    return OrthotropicMaterial(
        E1=mat.E1,
        E2=mat.E3,
        E3=mat.E2,
        G12=mat.G13,
        G13=mat.G12,
        G23=mat.G23,
        nu12=mat.nu13,
        nu13=mat.nu12,
        nu23=nu32,
        rho=mat.rho,
        name=None if mat.name is None else f"{mat.name}_swap23",
    )


def anba_to_secfem_input(
    mat: Material, fiber_deg: float, plane_deg: float
) -> SecfemPlacement:
    """SONATA / ANBA ``(card, fiber, plane)`` → secfem placement. The card is forwarded unchanged."""
    return SecfemPlacement(material=mat, frame=anba_frame(fiber_deg, plane_deg))


def secfem_to_anba_input(mat: Material, frame: np.ndarray) -> AnbaPlacement:
    """secfem ``(card, frame)`` → ANBA placement. Inverse of the drop-in."""
    fiber, plane = anba_angles(frame)
    return AnbaPlacement(material=mat, fiber_deg=fiber, plane_deg=plane)
