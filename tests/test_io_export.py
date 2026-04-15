"""PDB B-factor export."""

from pathlib import Path

from psax.io.export import write_pdb_bfactors_per_residue


def test_write_bfactors(tmp_path: Path) -> None:
  pdb = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  N   ALA A   2       2.000   1.000   0.000  1.00  0.00           N
ATOM      4  CA  ALA A   2       3.500   1.000   0.000  1.00  0.00           C
"""
  inp = tmp_path / "in.pdb"
  out = tmp_path / "out.pdb"
  inp.write_text(pdb)
  write_pdb_bfactors_per_residue(inp, out, [1.5, 2.5], atom_name="CA")
  text = out.read_text()
  assert "1.50" in text or "  1.50" in text
