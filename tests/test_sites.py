"""The site table: which residues and atoms of one file are sites."""

from pathlib import Path

import numpy as np
import pytest

from structure_files import atom_line, backbone_xyz, chain_text, write_models

pytest.importorskip("proxide")
from psax.io import sites  # noqa: E402

pytestmark = pytest.mark.unit


def _write(tmp_path: Path, text: str, name: str = "x.pdb") -> Path:
  path = tmp_path / name
  path.write_text(text)
  return path


def test_table_carries_names_numbers_and_coordinates(tmp_path: Path) -> None:
  xyz = backbone_xyz(3)
  text = chain_text(xyz, chain="B", res_names=["ALA", "GLY", "SER"], numbers=[5, 6, 7])
  out = sites.load_sites(_write(tmp_path, text))
  assert out.chain.tolist() == ["B"] * 3
  assert out.number.tolist() == [5, 6, 7]
  assert out.res_name.tolist() == ["ALA", "GLY", "SER"]
  assert out.atom_name.tolist() == ["CA"] * 3
  assert out.altloc.tolist() == [""] * 3
  np.testing.assert_allclose(out.coords, xyz[:, 1], atol=1e-3)


def test_chains_are_sorted_by_name_and_selected_by_name(tmp_path: Path) -> None:
  text = chain_text(backbone_xyz(2), chain="B") + chain_text(backbone_xyz(2, shift=(30, 0, 0)), chain="A")
  path = _write(tmp_path, text)
  assert sites.load_sites(path).chain.tolist() == ["A", "A", "B", "B"]
  assert sites.load_sites(path, chains=["B"]).chain.tolist() == ["B", "B"]
  with pytest.raises(ValueError, match="no chain 'C'"):
    sites.load_sites(path, chains=["C"])


def test_insertion_codes_are_kept(tmp_path: Path) -> None:
  xyz = backbone_xyz(2)
  text = "".join(
    atom_line(4 * r + a + 1, name, "ALA", "A", 2, xyz[r, a], icode=" A"[r])
    for r in range(2)
    for a, name in enumerate(("N", "CA", "C", "O"))
  )
  out = sites.load_sites(_write(tmp_path, text))
  assert out.number.tolist() == [2, 2]
  assert out.icode.tolist() == ["", "A"]


def test_modified_and_unbonded_residues_are_left_out_and_listed(tmp_path: Path) -> None:
  names = ["ALA", "ALA", "MSE", "ALA", "ALA"]
  text = chain_text(backbone_xyz(5), res_names=names) + chain_text(backbone_xyz(1, shift=(40, 0, 0)), numbers=[9])
  path = _write(tmp_path, text)
  out = sites.load_sites(path)
  assert out.number.tolist() == [1, 2, 4, 5]
  assert [(d[1], d[4]) for d in out.dropped] == [
    (3, "not a standard amino acid"),
    (9, "not peptide-bonded to a neighbour"),
  ]
  assert sites.load_sites(path, residues="any_with_ca").number.tolist() == [1, 2, 3, 4, 5, 9]


def test_residue_without_ca_stays_in_the_sequence(tmp_path: Path) -> None:
  out = sites.load_sites(_write(tmp_path, chain_text(backbone_xyz(4), omit={(1, "CA")})))
  assert out.number.tolist() == [1, 3, 4]
  assert out.res_number.tolist() == [1, 2, 3, 4]
  assert out.res_reason.tolist() == ["", "no CA atom", "", ""]


def _disordered(tmp_path: Path, atom: str) -> Path:
  """Residue 2 has two locations of ``atom``; location B has the higher occupancy."""
  xyz = backbone_xyz(3)
  text = ""
  serial = 1
  for r in range(3):
    for a, name in enumerate(("N", "CA", "C", "O")):
      if r == 1 and name == atom:
        for alt, occ, dz in (("A", 0.4, 0.0), ("B", 0.6, 0.5)):
          text += atom_line(serial, name, "ALA", "A", 2, xyz[r, a] + (0, 0, dz), altloc=alt, occupancy=occ)
          serial += 1
      else:
        text += atom_line(serial, name, "ALA", "A", r + 1, xyz[r, a])
        serial += 1
  return _write(tmp_path, text)


def test_disordered_ca_drops_the_residue_unless_asked(tmp_path: Path) -> None:
  path = _disordered(tmp_path, "CA")
  assert sites.load_sites(path).number.tolist() == [1, 3]
  kept = sites.load_sites(path, altloc="highest_occupancy")
  assert kept.number.tolist() == [1, 2, 3]
  assert kept.altloc.tolist() == ["", "B", ""]


def test_disordered_side_atom_is_missing_from_named_selections_only(tmp_path: Path) -> None:
  path = _disordered(tmp_path, "O")
  backbone = sites.load_sites(path, selection="backbone")
  assert len(backbone) == 11
  assert len(sites.load_sites(path, selection="all")) == 12
  assert len(sites.load_sites(path, selection="backbone", altloc="highest_occupancy")) == 12


def test_selections(tmp_path: Path) -> None:
  xyz = backbone_xyz(2)
  text = chain_text(xyz) + atom_line(9, "CB", "ALA", "A", 2, xyz[1, 1] + (0, 1.5, 0))
  path = _write(tmp_path, text)
  assert sites.load_sites(path, selection="CAB").atom_name.tolist() == ["CA", "CA", "CB"]
  assert sites.load_sites(path, selection="backbone").atom_name.tolist() == ["N", "CA", "C", "O"] * 2
  assert sites.load_sites(path, selection="all").atom_name.tolist()[-1] == "CB"
  mean = sites.load_sites(path, selection="backbone_mean")
  np.testing.assert_allclose(mean.coords, xyz.mean(axis=1), atol=1e-3)


def test_models(tmp_path: Path) -> None:
  path = write_models(tmp_path / "two.pdb", [chain_text(backbone_xyz(3)), chain_text(backbone_xyz(2))])
  assert len(sites.load_sites(path)) == 3
  assert len(sites.load_sites(path, model=1)) == 2
  with pytest.raises(ValueError, match="model 2"):
    sites.load_sites(path, model=2)


def test_mmcif_models_and_author_numbering(tmp_path: Path) -> None:
  columns = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id "
    "pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_asym_id "
    "pdbx_PDB_model_num"
  ).split()
  text = "data_t\nloop_\n" + "".join(f"_atom_site.{c}\n" for c in columns)
  serial = 1
  for model, length in ((1, 3), (2, 2)):
    xyz = backbone_xyz(length)
    for r in range(length):
      for a, name in enumerate(("N", "CA", "C", "O")):
        x, y, z = xyz[r, a]
        text += f"ATOM {serial} {name[0]} {name} . ALA A {r + 1} ? {x:.3f} {y:.3f} {z:.3f} 1.0 0.0 {r + 11} bb {model}\n"
        serial += 1
  path = _write(tmp_path, text + "#\n", "two.cif")
  first = sites.load_sites(path)
  assert first.chain.tolist() == ["bb"] * 3
  assert first.number.tolist() == [11, 12, 13]
  assert first.icode.tolist() == [""] * 3
  assert len(sites.load_sites(path, model=1)) == 2


def test_file_without_sites_is_refused(tmp_path: Path) -> None:
  xyz = backbone_xyz(3)
  text = "".join(atom_line(r + 1, "CA", "ALA", "A", r + 1, xyz[r, 1]) for r in range(3))
  path = _write(tmp_path, text)
  with pytest.raises(ValueError, match="any_with_ca"):
    sites.load_sites(path)
  assert len(sites.load_sites(path, residues="any_with_ca")) == 3
