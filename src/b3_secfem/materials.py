"""Material data models and 6x6 stiffness builders.

Voigt convention used throughout the package:
    sigma = (s11, s22, s33, s23, s13, s12)
    epsilon = (e11, e22, e33, 2*e23, 2*e13, 2*e12)   (engineering shears)

Material principal frame: axis 1 = fibre, axis 2 = in-ply transverse,
axis 3 = ply normal; placed by a frame (vectors e1, e2, e3), see ``RegionMat``.
The local stiffness is b3_mat's (``b3_mat.matdb_json.C_local``); these models are only the input schema.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class IsotropicMaterial(BaseModel):
    """Isotropic 3D material."""

    model_config = ConfigDict(extra="forbid")

    E: float = Field(..., gt=0, description="Young's modulus [Pa]")
    nu: float = Field(..., ge=0.0, lt=0.5, description="Poisson's ratio")
    rho: float = Field(
        ..., gt=0.0, description="Density [kg/m^3] (required; no default)"
    )
    name: str | None = None

    def stiffness(self) -> dict:
        """Canonical b3_matdb/1 stiffness block."""
        return {"type": "iso", "E": self.E, "nu": self.nu}

    def C_local(self) -> np.ndarray:
        """6x6 stiffness in the (unrotated) principal frame, Voigt order (b3_mat)."""
        from b3_mat.matdb_json import C_local

        return C_local(self.stiffness())


class OrthotropicMaterial(BaseModel):
    """Orthotropic 3D material in (1, 2, 3) principal frame.

    Axis 1 = fibre, 2 = in-ply, 3 = ply normal. The identity frame maps
    1 → +x, 2 → +y, 3 → +z.
    """

    model_config = ConfigDict(extra="forbid")

    E1: float = Field(..., gt=0, description="Young's modulus, fibre [Pa]")
    E2: float = Field(..., gt=0, description="Young's modulus, transverse-2 [Pa]")
    E3: float = Field(..., gt=0, description="Young's modulus, transverse-3 [Pa]")
    G12: float = Field(..., gt=0, description="Shear modulus 1-2 [Pa]")
    G13: float = Field(..., gt=0, description="Shear modulus 1-3 [Pa]")
    G23: float = Field(..., gt=0, description="Shear modulus 2-3 [Pa]")
    nu12: float = Field(..., description="Major Poisson 1-2")
    nu13: float = Field(..., description="Major Poisson 1-3")
    nu23: float = Field(..., description="Major Poisson 2-3")
    rho: float = Field(
        ..., gt=0.0, description="Density [kg/m^3] (required; no default)"
    )
    name: str | None = None

    def stiffness(self) -> dict:
        """Canonical b3_matdb/1 stiffness block (same axes and names)."""
        return {
            "type": "ortho",
            **{
                k: getattr(self, k)
                for k in ("E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13", "nu23")
            },
        }

    def C_local(self) -> np.ndarray:
        """6x6 orthotropic stiffness in (1,2,3) frame, Voigt order (b3_mat)."""
        from b3_mat.matdb_json import C_local

        return C_local(self.stiffness())

    @classmethod
    def from_b3_mat(cls, mat) -> OrthotropicMaterial:
        """Adapt a b3_mat.OrthotropicMaterial.

        b3_mat uses (x, y, z) names with z out-of-plane. We map x->1, y->2,
        z->3 so the principal frame aligns with how the user authored it.
        Caller is responsible for the frame that places axis 1 (e.g. on the beam axis).
        """
        return cls(
            E1=mat.Ex,
            E2=mat.Ey,
            E3=mat.Ez,
            G12=mat.Gxy,
            G13=mat.Gxz,
            G23=mat.Gyz,
            nu12=mat.nuxy,
            nu13=mat.nuxz,
            nu23=mat.nuyz,
            rho=mat.rho,
            name=mat.name,
        )


Material = IsotropicMaterial | OrthotropicMaterial
