"""Write per-residue scalar fields to PDB B-factor columns (no BioPython)."""

from __future__ import annotations

from pathlib import Path


def pdb_residue_identities(path: str | Path, atom_name: str = "CA") -> list[tuple[str, int, str]]:
  """``(chain, number, insertion code)`` of each record that the B-factor writer would fill."""
  target = atom_name.strip().upper()
  return [
    (line[21].strip(), int(line[22:26]), line[26].strip())
    for line in Path(path).read_text().splitlines()
    if line.startswith(("ATOM", "HETATM")) and len(line) >= 66 and line[12:16].strip().upper() == target
  ]


def write_pdb_bfactors_per_residue(
  template_pdb: str | Path,
  output_pdb: str | Path,
  b_per_residue: list[float] | tuple[float, ...],
  *,
  atom_name: str = " CA ",
) -> None:
  """Copy ``template_pdb`` to ``output_pdb``, setting B-factor for ``atom_name`` per residue.

  Uses fixed-width PDB columns 61-66 (0-based slice ``[60:66]``) for temperature factor.
  Increments residue counter on ATOM lines matching ``atom_name`` (strip-aware match).
  """
  template_pdb = Path(template_pdb)
  output_pdb = Path(output_pdb)
  lines = template_pdb.read_text().splitlines()
  out: list[str] = []
  res_idx = 0
  target = atom_name.strip().upper()
  for line in lines:
    if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
      atom = line[12:16].strip().upper()
      if atom == target and res_idx < len(b_per_residue):
        b = float(b_per_residue[res_idx])
        bf = f"{b:6.2f}"[:6]
        line = line[:60] + bf + line[66:]
        res_idx += 1
    out.append(line)
  output_pdb.write_text("\n".join(out) + "\n")
