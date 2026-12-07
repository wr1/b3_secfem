"""CLI flags and machine-readable output (no FEM required)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import b3_secfem
from b3_secfem.cli import _result_to_json, main


def _fake_result(**overrides):
    base = dict(
        K=np.eye(6) * 2.0,
        M=np.eye(6) * 0.5,
        shear_center=(0.1, 0.2),
        tension_center=(0.0, 0.0),
        mass_center=(0.03, 0.04),
        backend="fenicsx",
        K_section_xy=1.23e6,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _write_spec(tmp_path: Path, **extra) -> Path:
    spec = {
        "mesh_path": "x.xdmf",
        "region_materials": {
            "1": {
                "material": {"type": "isotropic", "E": 1e9, "nu": 0.3, "rho": 1000},
                "e1": [1, 0, 0],
                "e2": [0, 1, 0],
                "e3": [0, 0, 1],
            }
        },
        **extra,
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    return p


def test_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--json" in out or "-j" in out
    assert "--backend" in out


def test_cli_missing_spec_is_exit_2_without_traceback(capsys):
    assert main(["/nonexistent/path/spec.json"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: FileNotFoundError") and "Traceback" not in err


def _fake_solve(seen):
    def solve(inp, backend):
        seen.append(backend)
        return _fake_result(backend=backend)

    return solve


def test_cli_json_output(monkeypatch, tmp_path: Path, capsys):
    p = _write_spec(tmp_path, backend="fenicsx")
    seen = []
    monkeypatch.setattr(b3_secfem, "solve", _fake_solve(seen))
    rc = main([str(p), "--json"])
    assert seen == ["fenicsx"]  # the spec's backend reaches solve
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["K"]) == 6
    assert len(data["K"][0]) == 6
    assert data["K"][0][0] == 2.0
    assert data["M"][1][1] == 0.5
    assert data["shear_center"] == [0.1, 0.2]
    assert data["backend"] == "fenicsx"
    assert data["K_section_xy"] == 1.23e6


def test_cli_json_short_flag(monkeypatch, tmp_path: Path, capsys):
    p = _write_spec(tmp_path, backend="fenicsx")
    seen = []
    monkeypatch.setattr(b3_secfem, "solve", _fake_solve(seen))
    rc = main([str(p), "-j", "--backend", "mfem"])
    assert rc == 0
    assert seen == ["mfem"]  # --backend overrides the spec
    data = json.loads(capsys.readouterr().out)
    assert data["backend"] == "mfem"


def test_result_to_json_numeric_only():
    res = _fake_result()
    res.mesh = object()  # must not appear in payload
    payload = _result_to_json(res)
    assert "mesh" not in payload
    assert "u_solutions" not in payload
    assert set(payload) >= {
        "K",
        "M",
        "shear_center",
        "tension_center",
        "mass_center",
        "backend",
    }


def test_spec_without_frame_vectors_raises():
    from b3_secfem.cli import _build_input

    reg = {
        "material": {"type": "isotropic", "E": 1e9, "nu": 0.3, "rho": 1000},
        "e1": [1, 0, 0],
        "e2": [0, 1, 0],
    }
    with pytest.raises(ValueError, match="e3"):
        _build_input({"mesh_path": "x.xdmf", "region_materials": {"1": reg}})
    reg = {
        "material": {"E": 1e9, "nu": 0.3, "rho": 1000},
        "e1": [1, 0, 0],
        "e2": [0, 1, 0],
        "e3": [0, 0, 1],
    }
    with pytest.raises(ValueError, match="material type"):
        _build_input({"mesh_path": "x.xdmf", "region_materials": {"1": reg}})


def test_cli_no_backend_is_an_error(monkeypatch, tmp_path: Path, capsys):
    p = _write_spec(tmp_path)
    monkeypatch.setattr(b3_secfem, "solve", _fake_solve([]))
    assert main([str(p), "-j"]) == 2
    assert "no backend" in capsys.readouterr().err


def test_cli_bad_input_is_exit_2_without_traceback(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setattr(b3_secfem, "solve", _fake_solve([]))
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json")
    assert main([str(bad_json), "--backend", "mfem"]) == 2
    assert "JSONDecodeError" in capsys.readouterr().err
    # unknown spec key (typo) -> pydantic names it
    p = _write_spec(tmp_path, linear_solvr="lu")
    assert main([str(p), "--backend", "mfem"]) == 2
    err = capsys.readouterr().err
    assert "linear_solvr" in err and "Traceback" not in err
    # invalid value
    p = _write_spec(tmp_path, assembly="fast")
    assert main([str(p), "--backend", "mfem"]) == 2
    assert "assembly" in capsys.readouterr().err


def test_spec_passes_solver_fields_and_rejects_per_cell(tmp_path: Path):
    from b3_secfem.cli import _build_input

    reg = {
        "material": {"type": "isotropic", "E": 1e9, "nu": 0.3, "rho": 1000},
        "e1": [1, 0, 0],
        "e2": [0, 1, 0],
        "e3": [0, 0, 1],
    }
    inp = _build_input(
        {
            "mesh_path": "x.xdmf",
            "region_materials": {"1": reg},
            "degree": 1,
            "linear_solver": "lu",
            "assembly": "numpy",
        }
    )
    assert (inp.degree, inp.linear_solver, inp.assembly) == (1, "lu", "numpy")
    with pytest.raises(ValueError, match="per_cell_frame"):
        _build_input(
            {
                "mesh_path": "x.xdmf",
                "region_materials": {"1": reg},
                "per_cell_frame": [],
            }
        )


def test_mesh_path_is_relative_to_the_spec_file(monkeypatch, tmp_path: Path):
    """Run from any cwd: a relative mesh_path resolves next to the spec; absolute stays."""
    (tmp_path / "case").mkdir()
    p = _write_spec(tmp_path / "case", backend="mfem")
    got = []
    monkeypatch.setattr(
        b3_secfem, "solve", lambda inp, backend: got.append(inp) or _fake_result()
    )
    monkeypatch.chdir("/")
    assert main([str(p), "-j"]) == 0
    assert got[0].mesh_path == tmp_path / "case" / "x.xdmf"


def test_logging_is_quiet_unless_verbose(monkeypatch, tmp_path: Path, capsys):
    import logging

    p = _write_spec(tmp_path, backend="mfem")
    monkeypatch.setattr(b3_secfem, "solve", _fake_solve([]))
    for args, level in (([], logging.WARNING), (["-v"], logging.INFO)):
        logging.getLogger().handlers.clear()  # basicConfig is a no-op if handlers exist
        assert main([str(p), "-j", *args]) == 0
        assert logging.getLogger().level == level
    logging.getLogger().handlers.clear()
