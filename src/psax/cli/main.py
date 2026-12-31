"""Console entry: ``psax``."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from psax.diagnostics import PSAWarning
from psax.io.export import pdb_residue_identities, read_template, write_pdb_bfactors_per_residue
from psax.run.pipeline import run_pairwise_psa_from_structures

app = typer.Typer(
  invoke_without_command=True,
  add_completion=False,
  help="PSAX: JAX Protein Strain Analysis",
)


def _version_string() -> str:
  try:
    from importlib.metadata import version

    return version("psax")
  except Exception:
    return "0.0.0"


@app.callback()
def _root(
  ctx: typer.Context,
  version: Annotated[
    bool,
    typer.Option(
      "--version",
      "-V",
      is_eager=True,
      help="Print version and exit.",
    ),
  ] = False,
) -> None:
  if version:
    typer.echo(_version_string())
    raise typer.Exit()
  if ctx.invoked_subcommand is None:
    typer.echo(ctx.get_help())
    raise typer.Exit()


def _fail(message: object) -> typer.Exit:
  """Print one line and return the exit to raise."""
  typer.echo(str(message), err=True)
  return typer.Exit(code=1)


def _require_template(path: Path) -> None:
  """Exit with a message if values cannot be written into the template PDB."""
  try:
    read_template(path)
  except (ValueError, OSError) as exc:
    raise _fail(exc) from exc


def _write_bfactors(template: Path, output: Path, values: list[float], atom_name: str) -> int:
  """Write B-factors, echoing warnings; exit with a message if it cannot be done."""
  try:
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always", PSAWarning)
      unfilled = write_pdb_bfactors_per_residue(template, output, values, atom_name=atom_name)
  except (ValueError, OSError) as exc:
    raise _fail(exc) from exc
  for warning in caught:
    typer.echo(f"Warning: {warning.message}", err=True)
  return unfilled


def _require_writable(path: Path) -> None:
  """Exit with a message if ``path`` cannot become a file."""
  if path.is_dir():
    raise _fail(f"cannot write {path}: it is a folder")
  if not path.parent.is_dir():
    raise _fail(f"cannot write {path}: the folder {path.parent} does not exist")
  if not os.access(path if path.exists() else path.parent, os.W_OK):
    raise _fail(f"cannot write {path}: permission denied")


@app.command("version")
def cmd_version() -> None:
  """Print package version."""
  typer.echo(_version_string())


@app.command("run")
def cmd_run(
  ref: Annotated[Path, typer.Argument(help="Reference structure (PDB/mmCIF).")],
  deformed: Annotated[Path, typer.Argument(help="Deformed structure (PDB/mmCIF).")],
  out: Annotated[Path | None, typer.Option("--out", "-o", help="Write NPZ with arrays from the pipeline.")] = None,
  bfactors_out: Annotated[
    Path | None,
    typer.Option("--bfactors-out", help="Write PDB with per-residue B-factors (needs --template-pdb)."),
  ] = None,
  template_pdb: Annotated[
    Path | None,
    typer.Option("--template-pdb", help="Template for B-factor column copy (usually same as reference)."),
  ] = None,
  selection: Annotated[str, typer.Option(help="CA, CAB, backbone (4 sites), backbone_mean or all.")] = "CA",
  chains: Annotated[str | None, typer.Option(help="Reference chain names, comma separated.")] = None,
  chain_map: Annotated[
    str | None,
    typer.Option("--chain-map", help="Reference=deformed chain names, e.g. 'A=B,B=A'."),
  ] = None,
  pairing: Annotated[str, typer.Option(help="sequence (needs Biopython) or position.")] = "sequence",
  residues: Annotated[str, typer.Option(help="psa or any_with_ca.")] = "psa",
  altloc: Annotated[str, typer.Option(help="psa or highest_occupancy.")] = "psa",
  ref_model: Annotated[int, typer.Option(help="Model of the reference file, from 0.")] = 0,
  def_model: Annotated[int, typer.Option(help="Model of the deformed file, from 0.")] = 0,
  weights: Annotated[str, typer.Option(help="intersect, union, linear or minimal.")] = "intersect",
  r_inner: Annotated[float | None, typer.Option(help="Inner radius (Å) of linear weights [6].")] = None,
  r_outer: Annotated[float | None, typer.Option(help="Outer radius (Å) of linear weights [8].")] = None,
  radius: Annotated[float | None, typer.Option(help="Cutoff (Å) of intersect and union weights [6].")] = None,
  neighbors: Annotated[int | None, typer.Option(help="Neighbour count of minimal weights [3].")] = None,
  axis_convention: Annotated[str, typer.Option(help="Rotation axis: right_handed or psa.")] = "right_handed",
  x64: Annotated[bool, typer.Option("--x64", help="Compute in float64 (default float32).")] = False,
  align: Annotated[bool, typer.Option(help="Kabsch-align deformed onto reference before PSA.")] = False,
) -> None:
  """Load two structures, match their sites, and compute per-site strain and rotation (needs proxide)."""
  try:
    import proxide  # noqa: F401
  except ImportError as exc:
    typer.echo(
      "proxide is required for `psax run`. Install proxide from source (it is not on PyPI), "
      "e.g. `pip install /path/to/proxide` in the same environment as psax.",
      err=True,
    )
    raise typer.Exit(code=1) from exc

  if bfactors_out is not None and template_pdb is None:
    typer.echo("--bfactors-out requires --template-pdb", err=True)
    raise typer.Exit(code=1)
  if bfactors_out is not None:
    _require_template(template_pdb)
  for output in (out, bfactors_out):
    if output is not None:
      _require_writable(output)

  if x64:
    import jax

    jax.config.update("jax_enable_x64", True)

  caught: list[warnings.WarningMessage] = []
  try:
    mapping = None
    if chain_map is not None:
      items = [item.split("=") for item in chain_map.split(",")]
      if any(len(item) != 2 for item in items) or len({item[0] for item in items}) != len(items):
        msg = f"--chain-map takes 'ref=def' pairs with each reference chain once, got {chain_map!r}"
        raise ValueError(msg)
      mapping = dict(items)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always", PSAWarning)
      result = run_pairwise_psa_from_structures(
        str(ref),
        str(deformed),
        selection=selection,  # type: ignore[arg-type]
        chains=None if chains is None else chains.split(","),
        chain_map=mapping,
        pairing=pairing,  # type: ignore[arg-type]
        residues=residues,  # type: ignore[arg-type]
        altloc=altloc,  # type: ignore[arg-type]
        ref_model=ref_model,
        def_model=def_model,
        weights=weights,
        r_inner=r_inner,
        r_outer=r_outer,
        radius=radius,
        neighbors=neighbors,
        axis_convention=axis_convention,
        align_kabsch=align,
      )
  except (ValueError, ImportError, OSError) as exc:
    typer.echo(str(exc), err=True)
    raise typer.Exit(code=1) from exc

  for warning in caught:
    if issubclass(warning.category, PSAWarning):
      typer.echo(f"Warning: {warning.message}", err=True)

  for side, dropped in (("reference", result.ref_dropped), ("deformed", result.def_dropped)):
    if dropped:
      typer.echo(f"{len(dropped)} residues of the {side} file give no site", err=True)
  for side, unmatched in (("reference", result.unmatched_ref_chains), ("deformed", result.unmatched_def_chains)):
    if unmatched:
      typer.echo(f"Unmatched {side} chains: {', '.join(unmatched)}", err=True)

  if bfactors_out is not None and template_pdb is not None:
    labels = result.ref_labels
    sites = list(zip(labels.chain.tolist(), labels.number.tolist(), labels.icode.tolist()))
    try:
      records = pdb_residue_identities(template_pdb, "CA")
    except ValueError as exc:
      raise _fail(f"{template_pdb}: cannot read a residue number ({exc})") from exc
    if selection not in ("CA", "backbone_mean") or records != sites:
      typer.echo(
        "--bfactors-out writes one value per CA record of the template in order, so the template's "
        "CA records must be exactly the matched reference sites (selection CA or backbone_mean). "
        "They are not, and values would land on other residues; nothing was written.",
        err=True,
      )
      raise typer.Exit(code=1)

  if out is not None:
    try:
      np.savez_compressed(out, **result.as_numpy_dict())
    except OSError as exc:
      raise _fail(exc) from exc
    typer.echo(f"Wrote {out}")

  if bfactors_out is not None and template_pdb is not None:
    # Scalar summary: Frobenius norm of Green–Lagrange strain per site
    scalars = np.linalg.norm(np.asarray(result.green_lagrange_strain), axis=(1, 2))
    missing = np.flatnonzero(~np.isfinite(scalars))
    if missing.size:
      marked = np.asarray(result.rank_deficient)
      labels = result.ref_labels
      why: dict[str, list[str]] = {}
      for i in missing:
        reason = (
          "rank-deficient: the neighbours do not span three directions"
          if marked[i]
          else "the computed strain is not finite"
        )
        why.setdefault(reason, []).append(f"{labels.chain[i]} {labels.number[i]}{labels.icode[i]}")
      sites = "; ".join(f"{', '.join(names)} ({reason})" for reason, names in why.items())
      raise _fail(f"{bfactors_out} was not written: no strain value at {sites}")
    _write_bfactors(template_pdb, bfactors_out, scalars.tolist(), "CA")
    typer.echo(f"Wrote {bfactors_out}")


@app.command("emit-stablehlo")
def cmd_emit_stablehlo(
  out: Annotated[Path, typer.Option("--out", "-o", help="Output path for serialized JAX export.")],
  n_sites: Annotated[int, typer.Option("--n", "-n", help="Static number of sites N (coordinates (N, 3)).")],
  n_edges: Annotated[int, typer.Option("--edges", "-e", help="Static number of directed edges E.")],
  method: Annotated[str, typer.Option(help="Per-site solver: solve | lstsq | svd (export-static).")] = "solve",
  ridge_eps: Annotated[float, typer.Option(help="Tikhonov on D (export-static).")] = 0.0,
  dtype: Annotated[str, typer.Option(help="Floating dtype: f32 or f64.")] = "f64",
) -> None:
  """Serialize the PSA strain pipeline (F → Green–Lagrange → principal eigenvalues) via jax.export."""
  if method not in ("solve", "lstsq", "svd"):
    typer.echo("method must be one of: solve, lstsq, svd", err=True)
    raise typer.Exit(code=1)
  if dtype.lower() not in ("f32", "f64", "float32", "float64"):
    typer.echo("dtype must be f32 or f64", err=True)
    raise typer.Exit(code=1)
  if n_sites < 1 or n_edges < 1:
    typer.echo("--n and --edges must each be at least one", err=True)
    raise typer.Exit(code=1)

  _require_writable(out)
  if not np.isfinite(ridge_eps):
    raise _fail(f"--ridge-eps must be finite, got {ridge_eps}")

  from psax.stablehlo import export_strain_pipeline, save_exported

  exp = export_strain_pipeline(
    n_sites,
    n_edges,
    method=method,  # type: ignore[arg-type]
    ridge_eps=ridge_eps,
    dtype=dtype,
  )
  try:
    save_exported(exp, out)
  except OSError as exc:
    raise _fail(exc) from exc
  typer.echo(f"Wrote serialized export to {out}")


@app.command("export")
def cmd_export(
  template_pdb: Annotated[Path, typer.Argument(help="Input PDB (atom lines copied).")],
  output_pdb: Annotated[Path, typer.Argument(help="Output PDB path.")],
  values: Annotated[
    str | None,
    typer.Option(
      "--values",
      help='Comma-separated B-factors, e.g. "1.0,2.0,3.0"',
    ),
  ] = None,
  values_file: Annotated[
    Path | None,
    typer.Option("--values-file", help="One float per line (optional)."),
  ] = None,
  atom_name: Annotated[str, typer.Option(help="Atom name to match (PDB columns 13–16).")] = "CA",
) -> None:
  """Copy a PDB and set B-factors on matching atoms (no BioPython)."""
  if values is None and values_file is None:
    typer.echo("Provide --values or --values-file", err=True)
    raise typer.Exit(code=1)
  if values is not None and values_file is not None:
    typer.echo("Use only one of --values or --values-file", err=True)
    raise typer.Exit(code=1)
  _require_template(template_pdb)
  _require_writable(output_pdb)

  if values is not None:
    items = values.split(",") if values.strip() else []
    where = "field {} of --values"
  else:
    assert values_file is not None
    try:
      items = values_file.read_text().splitlines()
    except UnicodeDecodeError as exc:
      raise _fail(f"{values_file} is not a text file") from exc
    except OSError as exc:
      raise _fail(exc) from exc
    while items and not items[-1].strip():
      items.pop()
    where = "line {} of " + str(values_file).replace("{", "{{").replace("}", "}}")
  empty = next((i for i, item in enumerate(items, start=1) if not item.strip()), None)
  if empty is not None:
    raise _fail(f"{where.format(empty)} is empty, so later values would move to other residues")
  try:
    b_list = [float(item) for item in items]
  except ValueError as exc:
    raise _fail(f"every value must be a number: {exc}") from exc
  if not b_list:
    raise _fail("there are no values to write")
  if not np.isfinite(b_list).all():
    raise _fail("every value must be finite")

  unfilled = _write_bfactors(template_pdb, output_pdb, b_list, atom_name)
  if unfilled > 0:
    typer.echo(f"Warning: {unfilled} {atom_name} records had no value and keep their old B-factor", err=True)
  typer.echo(f"Wrote {output_pdb}")
