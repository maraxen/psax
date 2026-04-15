"""Console entry: ``psax``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from psax.io.export import write_pdb_bfactors_per_residue
from psax.run.pipeline import run_pairwise_psa_from_structures

app = typer.Typer(no_args_is_help=True, add_completion=False, help="PSAX: JAX Protein Strain Analysis")


def _version_string() -> str:
  try:
    from importlib.metadata import version

    return version("psax")
  except Exception:
    return "0.0.0"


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
  selection: Annotated[str, typer.Option(help="CA or backbone")] = "CA",
  r_inner: Annotated[float, typer.Option(help="Inner radius (Å) for linear decay weights.")] = 6.0,
  r_outer: Annotated[float, typer.Option(help="Outer radius (Å) for linear decay weights.")] = 8.0,
  align: Annotated[bool, typer.Option(help="Kabsch-align deformed onto reference before PSA.")] = False,
) -> None:
  """Load two structures, build weights, and compute per-site F and strain (needs proxide; install io extra)."""
  try:
    import proxide  # noqa: F401
  except ImportError as exc:
    typer.echo(
      "proxide is required for `psax run`. Install with: pip install 'psax[io]'",
      err=True,
    )
    raise typer.Exit(code=1) from exc

  if bfactors_out is not None and template_pdb is None:
    typer.echo("--bfactors-out requires --template-pdb", err=True)
    raise typer.Exit(code=1)

  sel: str = selection
  if sel not in ("CA", "backbone"):
    typer.echo("selection must be 'CA' or 'backbone'", err=True)
    raise typer.Exit(code=1)

  result = run_pairwise_psa_from_structures(
    str(ref),
    str(deformed),
    selection=sel,  # type: ignore[arg-type]
    r_inner=r_inner,
    r_outer=r_outer,
    align_kabsch=align,
  )

  if out is not None:
    np.savez_compressed(out, **result.as_numpy_dict())
    typer.echo(f"Wrote {out}")

  if bfactors_out is not None and template_pdb is not None:
    n = int(result.x_ref.shape[0])
    # Scalar summary: Frobenius norm of Green–Lagrange strain per site
    e = np.asarray(result.green_lagrange_strain)
    scalars = [float(np.linalg.norm(e[i])) for i in range(n)]
    write_pdb_bfactors_per_residue(template_pdb, bfactors_out, scalars, atom_name="CA")
    typer.echo(f"Wrote {bfactors_out}")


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

  if values is not None:
    b_list = [float(x.strip()) for x in values.split(",") if x.strip()]
  else:
    assert values_file is not None
    lines = values_file.read_text().splitlines()
    b_list = [float(line) for line in lines if line.strip()]

  write_pdb_bfactors_per_residue(template_pdb, output_pdb, b_list, atom_name=atom_name)
  typer.echo(f"Wrote {output_pdb}")
