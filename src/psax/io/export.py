"""Write per-residue scalar fields to PDB B-factor columns (no BioPython)."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

from psax.diagnostics import PSAWarning
from psax.io.models import require_readable


def read_template(path: str | Path) -> list[str]:
  """The lines of a PDB file that values can be written into.

  Raises:
    FileNotFoundError: if there is no such file.
    ValueError: if it is compressed, not text, mmCIF, or holds no atom record.

  """
  require_readable(path)
  try:
    lines = Path(path).read_text().splitlines()
  except UnicodeDecodeError as exc:
    msg = f"{path} is not a text PDB file"
    raise ValueError(msg) from exc
  if any(line.startswith(("data_", "_atom_site.")) for line in lines):
    msg = f"{path} is an mmCIF file; the template must be a PDB file"
    raise ValueError(msg)
  if not any(line.startswith(("ATOM", "HETATM")) for line in lines):
    msg = f"{path} has no atom records"
    raise ValueError(msg)
  return lines


def pdb_residue_identities(path: str | Path, atom_name: str = "CA") -> list[tuple[str, int, str]]:
  """``(chain, number, insertion code)`` of each record that the B-factor writer would fill."""
  target = atom_name.strip().upper()
  return [
    (line[21].strip(), int(line[22:26]), line[26].strip())
    for line in read_template(path)
    if line.startswith(("ATOM", "HETATM")) and len(line) >= 66 and line[12:16].strip().upper() == target
  ]


def write_pdb_bfactors_per_residue(
  template_pdb: str | Path,
  output_pdb: str | Path,
  b_per_residue: list[float] | tuple[float, ...],
  *,
  atom_name: str = " CA ",
) -> int:
  """Copy ``template_pdb`` to ``output_pdb``, setting B-factor for ``atom_name`` per residue.

  Uses fixed-width PDB columns 61-66 (0-based slice ``[60:66]``) for temperature factor.
  Increments residue counter on ATOM lines matching ``atom_name`` (strip-aware match).
  Nothing is written unless every value is finite, has a record to go to and fits its six
  columns. A large value gets fewer than two decimals, with one :class:`PSAWarning` per call.

  Returns:
    The number of matching records that had no value and keep their old B-factor.

  Raises:
    FileNotFoundError: if there is no template.
    ValueError: for an unusable template, a matching record without a B-factor column, more
      values than matching records, or a value that is not finite or too wide.

  """
  output_pdb = Path(output_pdb)
  bad = [i for i, b in enumerate(b_per_residue) if not math.isfinite(float(b))]
  if bad:
    msg = f"every value must be finite; {len(bad)} are not, the first at position {bad[0] + 1}"
    raise ValueError(msg)
  lines = read_template(template_pdb)
  out: list[str] = []
  res_idx = 0
  unfilled = 0
  rounded = 0
  target = atom_name.strip().upper()
  for number, line in enumerate(lines, start=1):
    if line.startswith(("ATOM", "HETATM")):
      if len(line) < 66:
        if line[12:16].strip().upper() == target:
          msg = (
            f"line {number} of {template_pdb} is a {target} record without a B-factor column, "
            "so later values would move to other residues; nothing was written"
          )
          raise ValueError(msg)
        out.append(line)
        continue
      atom = line[12:16].strip().upper()
      if atom == target and res_idx >= len(b_per_residue):
        unfilled += 1
      elif atom == target:
        b = float(b_per_residue[res_idx])
        # Two decimals, or fewer where the integer part needs the room.
        bf = next((t for t in (f"{b:6.{d}f}" for d in (2, 1, 0)) if len(t) <= 6), None)
        if bf is None:
          msg = f"the value {b:g} does not fit the six columns of a PDB B-factor"
          raise ValueError(msg)
        rounded += float(bf) != float(f"{b:.2f}")
        line = line[:60] + bf + line[66:]
        res_idx += 1
    out.append(line)
  if res_idx < len(b_per_residue):
    msg = (
      f"there are {len(b_per_residue)} values but only {res_idx} {target} records with a B-factor "
      f"column in {template_pdb}; nothing was written"
    )
    raise ValueError(msg)
  output_pdb.write_text("\n".join(out) + "\n")
  if rounded:
    msg = f"B-factors too large for two decimals were written with fewer: {rounded}"
    warnings.warn(msg, PSAWarning, stacklevel=2)
  return unfilled
