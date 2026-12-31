"""One test for each rule that the other tests would let go unnoticed."""

from pathlib import Path

import numpy as np
import pytest

from checks import assert_close
from psax.run.pipeline import run_pairwise_psa_from_structures
from psax.weights.pairwise import minimal_knn_weights
from structure_files import atom_line, backbone_xyz, mmcif_models

pytestmark = pytest.mark.unit

_NAMES = ("N", "CA", "C", "O")


def _records(tmp_path: Path, name: str, rows: list[dict]) -> str:
  path = tmp_path / name
  path.write_text("".join(atom_line(i + 1, chain="A", **row) for i, row in enumerate(rows)))
  return str(path)


def _rows(n: int = 3) -> list[dict]:
  xyz = backbone_xyz(n)
  return [
    {"name": name, "res_name": "ALA", "number": r + 1, "xyz": xyz[r, a]}
    for r in range(n)
    for a, name in enumerate(_NAMES)
  ]


def _sites(path: str, **options):
  pytest.importorskip("proxide")
  from psax.io.sites import load_sites

  return load_sites(path, **options)


def test_load_structure_picks_the_model_of_a_stacked_mmcif(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure

  first, second = backbone_xyz(3), backbone_xyz(3, shift=(0.0, 5.0, 0.0))
  path = tmp_path / "two.cif"
  path.write_text(mmcif_models([first, second]))
  assert_close(load_structure(str(path)).coordinates, first[:, 1], atol=1e-3)
  assert_close(load_structure(str(path), model=1).coordinates, second[:, 1], atol=1e-3)


def test_position_pairing_compares_insertion_codes(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  other = [row | ({"icode": "A"} if row["number"] == 2 else {}) for row in _rows()]
  with pytest.raises(ValueError, match="not the same residue"):
    run_pairwise_psa_from_structures(
      _records(tmp_path, "r.pdb", _rows()), _records(tmp_path, "d.pdb", other), pairing="position"
    )


def test_position_pairing_compares_atom_names(tmp_path: Path) -> None:
  pytest.importorskip("proxide")

  def without(atom: str) -> list[dict]:
    return [row for row in _rows(4) if not (row["number"] == 3 and row["name"] == atom)]

  with pytest.raises(ValueError, match="not the same residue"):
    run_pairwise_psa_from_structures(
      _records(tmp_path, "r.pdb", without("N")),
      _records(tmp_path, "d.pdb", without("O")),
      pairing="position",
      selection="backbone",
    )


def test_atoms_of_different_alternate_locations_do_not_bond(tmp_path: Path) -> None:
  rows = _rows()
  for row in rows:
    if (row["number"], row["name"]) == (2, "C"):
      row["altloc"] = "A"
    if (row["number"], row["name"]) == (3, "N"):
      row["altloc"] = "B"
  out = _sites(_records(tmp_path, "x.pdb", rows))
  assert_close(out.number, np.array([1, 2]))
  assert [(d[1], d[4]) for d in out.dropped] == [(3, "not peptide-bonded to a neighbour")]


def _two_records_of(rows: list[dict], number: int, atom: str, **second) -> list[dict]:
  out = []
  for row in rows:
    if (row["number"], row["name"]) == (number, atom):
      out += [row | {"altloc": "A"}, row | {"altloc": "B"} | second]
    else:
      out.append(row)
  return out


@pytest.mark.parametrize("selection", ["CA", "backbone", "all"])
def test_a_disordered_ca_drops_every_atom_of_the_residue(tmp_path: Path, selection: str) -> None:
  path = _records(tmp_path, "x.pdb", _two_records_of(_rows(), 2, "CA"))
  out = _sites(path, selection=selection)
  assert set(out.number.tolist()) == {1, 3}
  assert [(d[1], d[4]) for d in out.dropped] == [(2, "CA has alternate locations")]


@pytest.mark.parametrize("selection", ["CA", "all"])
def test_two_residue_names_at_one_position_drop_it(tmp_path: Path, selection: str) -> None:
  rows = _rows()
  for atom in _NAMES:  # two complete residues at position 2
    rows = _two_records_of(rows, 2, atom, res_name="SER")
  out = _sites(_records(tmp_path, "x.pdb", rows), selection=selection)
  assert set(out.number.tolist()) == {1, 3}
  assert [(d[1], d[4]) for d in out.dropped] == [(2, "more than one residue name at this position")]


def test_minimal_weights_skip_a_coincident_site() -> None:
  x = np.array([[0.0, 0, 0], [0, 0, 0], [1, 0, 0], [3, 0, 0]])
  assert_close(np.flatnonzero(minimal_knn_weights(x, 1)[0]), np.array([2]))
  assert_close(np.flatnonzero(minimal_knn_weights(x, 1, ties="index")[0]), np.array([1]))
