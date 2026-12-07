# Changelog

All notable changes to this project are documented here. Format: Keep a Changelog; versions: SemVer (pre-1.0: a minor bump may break the interface).

## [0.3.0.dev0] - unreleased

Clean cuts: removed names are gone, with no aliases, deprecation layer or re-export shims. Every removal is listed under *Removed*.

### Added
- `b3_secfem.mesh_io`: `SectionMesh`, `read_section_mesh` (meshio single-grid XDMF, dolfinx two-grid XDMF read with h5py, gxbeam VTU), `write_section_mesh`, `orient_ccw` (the one CCW winding fix). The mfem backend reads dolfinx-written tagged XDMF files.
- `b3_secfem.geometry`: dolfinx-free section builders returning `(SectionMesh, info)`: `rectangle`, `hollow_cylinder`, `solid_ellipse`, `hollow_ellipse`, `i_beam`, `airfoil_solid`, `airfoil_with_web`.
- `SectionInput.assembly` (`"bulk"` | `"numba"` | `"numpy"` | `"python"`) selects the mfem assembly engine; `backends.bulk_assemble.resolve_assembly`.
- `b3_secfem.__version__`.
- CLI: `-v/--verbose`.
- Tests: golden mfem K/M/centres (`tests/test_golden_mfem.py`, tolerance 1e-9 of the largest entry per matrix, 1e-10 m for centres), mesh_io, geometry, public-API (import weight, removed names), CLI errors and paths. The bulk-assembly and mfem full-solve tests no longer need dolfinx.
- CI: required `test-mfem` job with a coverage gate (75 % of `backends/mfem.py`), advisory `fenicsx` job (conda-forge, `ci/fenicsx-env.yml`), Dependabot for GitHub Actions. Extras: `viz`; `dev` gains `pytest-cov`.

### Changed
- `SectionInput`, `RegionMat`, `IsotropicMaterial` and `OrthotropicMaterial` reject unknown keys (`extra="forbid"`); `pydantic>=2.6`.
- Tags: one rule for every reader — the cell-data array named `cell_tags`. Other names (`tags`, `region`, `mat`, `*tag*`) are no longer read as tags.
- `mesh.write_quad_xdmf`, `mesh.from_gxbeam_vtu` (still returns a dict), `mesh.solver_cell_tags` and the mfem loader go through `mesh_io`.
- `import b3_secfem` loads no FEM package, scipy or meshio.
- CLI: `mesh_path` in a spec file is resolved relative to the spec file; every other key is a `SectionInput` field and is validated (unknown keys are errors; `per_cell_*` is rejected); bad input prints `error: ...` and exits 2 without a traceback (a missing spec file used to exit 1); logging is WARNING unless `-v`.
- sdist no longer ships `public/`, `examples/`, `.githooks/`, `dockb.json`, `uv.lock`. `matplotlib` moves from `dev` to the `viz` extra.
- CI runs `pytest tests/` (it ran 7 named files); `make test-pure` does the same. The pre-commit whitespace/EOF hooks now match files under `src/` and `tests/` (their `files:` regexes matched nothing).
- Version is `0.3.0.dev0`.

### Removed
- `SectionResult.elastic_center`, the `elastic_center` key of `post.compute_centres` and of the CLI `--json` payload, and the "Elastic centre" console line. It was the mass centre under a stiffness name. Use `tension_center`, `mass_center`, `shear_center`, or `elastic_center_decoupling` (the point `K_elastic_center` re-references K to).
- `b3_secfem.forms` and `b3_secfem.spaces` (re-exports of `backends.fenicsx.forms` / `.spaces`): import from `b3_secfem.backends.fenicsx`.
- `b3_secfem.solver.ALL_MODES`, `STAGE1_MODES`, `STAGE2_MODES` re-exports: import from `b3_secfem.backends.common`.
- `b3_secfem._meshlib`: use `b3_secfem.geometry` (builders return a `SectionMesh`; call `.write(path)`).
- Environment variable `B3_SECFEM_MFEM_ASSEMBLE` (and its `auto`/`py`/`integrator` aliases): use `SectionInput.assembly`. `resolve_assemble_mode` is replaced by `resolve_assembly(assembly)`.

### Known problems
- `b3_mat` is a core dependency and must provide `b3_mat.matdb_json`. The public `wr1/b3_mat` does not yet, so the GitHub CI jobs that install it from there fail until it is published. `uv.lock` points `b3_mat` at `../b3_mat` and is not regenerated here (no `uv lock --check` job).

## [0.2.1] - 2026-11-10
Last tagged release (see the git tag).
