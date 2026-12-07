"""Command-line entry point.

Usage:
    b3_secfem path/to/spec.json
    b3_secfem path/to/spec.json --backend mfem
    b3_secfem path/to/spec.json --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from .config import RegionMat, SectionInput
from .materials import IsotropicMaterial, OrthotropicMaterial


def _build_input(spec: dict, base_dir: Path = Path()) -> SectionInput:
    """Parse a JSON spec into a SectionInput.

    ``mesh_path`` is resolved relative to ``base_dir`` (the spec file's directory when
    run from the CLI). ``region_materials`` is parsed here; every other key is a
    ``SectionInput`` field (``degree``, ``backend``, ``linear_solver``, ``assembly``) and
    is validated by it, so an unknown key is an error. The per-cell mode
    (``per_cell_*``) is not available from JSON.

    JSON schema (region-based)::
        {
          "mesh_path": "section.xdmf",
          "degree": 2,
          "backend": "fenicsx",
          "region_materials": {
            "1": {
              "material": {"type": "isotropic", "E": 1e9, "nu": 0.3, "rho": 1000},
              "e1": [1, 0, 0], "e2": [0, 1, 0], "e3": [0, 0, 1]
            }
          }
        }
    """
    for key in ("mesh_path", "region_materials"):
        if key not in spec:
            raise ValueError(f"spec has no {key!r}")
    per_cell = [k for k in spec if k.startswith("per_cell")]
    if per_cell:
        raise ValueError(
            f"{per_cell}: per-cell inputs are not available from a JSON spec"
        )
    rm: dict[int, RegionMat] = {}
    # every region names its material type and its ply frame vectors (no identity / isotropic defaults)
    for k, entry in spec["region_materials"].items():
        m = entry["material"]
        kind = m.get("type")
        if kind == "orthotropic":
            mat = OrthotropicMaterial(**{kk: v for kk, v in m.items() if kk != "type"})
        elif kind == "isotropic":
            mat = IsotropicMaterial(**{kk: v for kk, v in m.items() if kk != "type"})
        else:
            raise ValueError(
                f"region {k}: material type must be 'orthotropic' or 'isotropic', got {kind!r}"
            )
        miss = [a for a in ("e1", "e2", "e3") if a not in entry]
        if miss:
            raise ValueError(
                f"region {k}: missing {miss} (the ply frame vectors are required)"
            )
        rm[int(k)] = RegionMat(
            material=mat, frame=np.column_stack([entry["e1"], entry["e2"], entry["e3"]])
        )
    rest = {k: v for k, v in spec.items() if k not in ("mesh_path", "region_materials")}
    mesh_path = base_dir / spec["mesh_path"]  # absolute paths stay absolute
    return SectionInput(mesh_path=mesh_path, region_materials=rm, **rest)


def _print_K(K: np.ndarray, console: Console) -> None:
    table = Table(title="K (6x6) [Fx, Fy, Fz, Mx, My, Mz]")
    for label in ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]:
        table.add_column(label, justify="right")
    for row in K:
        table.add_row(*[f"{v:.3e}" for v in row])
    console.print(table)


def _as_xy(pair: Any) -> list[float]:
    return [float(pair[0]), float(pair[1])]


def _result_to_json(res: Any) -> dict[str, Any]:
    """Numeric-only payload for scripts/CI — no FEM mesh/function objects."""
    payload: dict[str, Any] = {
        "K": np.asarray(res.K, dtype=float).tolist(),
        "M": np.asarray(res.M, dtype=float).tolist(),
        "shear_center": _as_xy(res.shear_center),
        "tension_center": _as_xy(res.tension_center),
        "mass_center": _as_xy(res.mass_center),
        "backend": getattr(res, "backend", "fenicsx"),
    }
    k_xy = getattr(res, "K_section_xy", None)
    if k_xy is not None:
        payload["K_section_xy"] = float(k_xy)
    return payload


def _run(args: argparse.Namespace):
    """Load the spec, build the input and solve; input errors propagate to ``main``."""
    with args.spec.open() as f:
        spec = json.load(f)
    inp = _build_input(spec, base_dir=args.spec.resolve().parent)
    backend = args.backend or spec.get("backend")
    if backend is None:
        raise ValueError(
            'no backend: pass --backend or set "backend" in the spec (fenicsx|mfem)'
        )

    from . import solve

    return solve(inp, backend=backend)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="b3_secfem cross-section solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'JSON may set "backend" (fenicsx|mfem). '
            "CLI --backend overrides the JSON value.\n"
            "\n"
            "Minimal JSON spec:\n"
            "  {\n"
            '    "mesh_path": "section.xdmf",\n'
            '    "region_materials": {\n'
            '      "1": {"material": {"type": "isotropic", "E": 1e9, "nu": 0.3, "rho": 1000},\n'
            '            "e1": [1, 0, 0], "e2": [0, 1, 0], "e3": [0, 0, 1]}\n'
            "    }\n"
            "  }\n"
            "\n"
            "A relative mesh_path is relative to the spec file. Exit codes: 0 ok, 2 bad\n"
            "usage or input (message on stderr, no traceback).\n"
            "\n"
            "Machine output: --json / -j writes K, M, centres, backend to stdout\n"
            "(stable contract for scripts; default remains the Rich human table)."
        ),
    )
    parser.add_argument("spec", type=Path, help="JSON input spec")
    parser.add_argument(
        "--backend",
        choices=("fenicsx", "mfem"),
        default=None,
        help='FEM backend (overrides JSON "backend" if set)',
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log solver progress (INFO)"
    )
    parser.add_argument(
        "--json",
        "-j",
        action="store_true",
        help="Emit numeric K/M/centres/backend as JSON on stdout (no Rich)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(message)s",
    )

    try:
        res = _run(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        # bad input (file, JSON, spec, validation, missing backend package): a message, not a traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        json.dump(_result_to_json(res), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    console = Console()
    _print_K(res.K, console)
    console.print(f"Shear centre:   {res.shear_center}")
    console.print(f"Tension centre: {res.tension_center}")
    console.print(f"Mass centre:    {res.mass_center}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
