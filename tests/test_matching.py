"""Matching the sites of two files by sequence, with an explicit chain mapping."""

from pathlib import Path

import pytest

from structure_files import backbone_xyz, chain_text

pytest.importorskip("proxide")
pytest.importorskip("Bio")
from psax.alignment.matching import match_sites  # noqa: E402
from psax.io.sites import load_sites  # noqa: E402

pytestmark = pytest.mark.unit

_NAMES = ["ALA", "GLY", "SER", "TRP", "LYS", "GLU", "PHE", "CYS"]


def _table(tmp_path: Path, stem: str, *chains: str, **options):
  path = tmp_path / f"{stem}.pdb"
  path.write_text("".join(chains))
  return load_sites(path, **options)


def _chain(names=_NAMES, *, chain="A", numbers=None, shift=(0.0, 0.0, 0.0), omit=frozenset()) -> str:
  return chain_text(
    backbone_xyz(len(names), shift=shift), chain=chain, res_names=list(names), numbers=numbers, omit=omit
  )


def test_unequal_lengths_and_numbering_are_matched_by_sequence(tmp_path: Path) -> None:
  ref = _table(tmp_path, "ref", _chain())
  other = _table(tmp_path, "def", _chain(_NAMES[2:], numbers=list(range(101, 107))))
  out = match_sites(ref, other)
  assert ref.number[out.ref_index].tolist() == [3, 4, 5, 6, 7, 8]
  assert other.number[out.def_index].tolist() == [101, 102, 103, 104, 105, 106]


def test_a_substituted_residue_is_matched(tmp_path: Path) -> None:
  changed = [*_NAMES[:3], "VAL", *_NAMES[4:]]
  out = match_sites(_table(tmp_path, "ref", _chain()), _table(tmp_path, "def", _chain(changed)))
  assert out.ref_index.tolist() == list(range(8))
  assert out.def_index.tolist() == list(range(8))


def test_atoms_are_matched_by_name_not_position(tmp_path: Path) -> None:
  ref = _table(tmp_path, "ref", _chain(), selection="backbone")
  other = _table(tmp_path, "def", _chain(omit={(1, "N")}), selection="backbone", residues="psa")
  out = match_sites(ref, other)
  assert ref.atom_name[out.ref_index].tolist() == other.atom_name[out.def_index].tolist()
  assert ref.number[out.ref_index].tolist() == other.number[out.def_index].tolist()


def test_residue_without_a_site_in_one_file_is_left_out(tmp_path: Path) -> None:
  ref = _table(tmp_path, "ref", _chain())
  other = _table(tmp_path, "def", _chain(omit={(4, "CA")}))
  out = match_sites(ref, other)
  assert ref.number[out.ref_index].tolist() == [1, 2, 3, 4, 6, 7, 8]
  assert other.number[out.def_index].tolist() == [1, 2, 3, 4, 6, 7, 8]


def test_chain_map_pairs_other_names_and_is_not_changed(tmp_path: Path) -> None:
  ref = _table(tmp_path, "ref", _chain(chain="A"))
  other = _table(tmp_path, "def", _chain(chain="A", shift=(40, 0, 0)), _chain(chain="B"))
  chain_map = {"A": "B"}
  out = match_sites(ref, other, chain_map=chain_map)
  assert chain_map == {"A": "B"}
  assert other.chain[out.def_index].tolist() == ["B"] * 8
  assert out.chain_pairs == (("A", "B"),)
  assert out.unmatched_def_chains == ("A",)


def test_swapped_chains(tmp_path: Path) -> None:
  chains = (_chain(chain="A"), _chain(chain="B", shift=(40, 0, 0)))
  ref, other = _table(tmp_path, "ref", *chains), _table(tmp_path, "def", *chains)
  out = match_sites(ref, other, chain_map={"A": "B", "B": "A"})
  assert ref.chain[out.ref_index].tolist() == ["A"] * 8 + ["B"] * 8
  assert other.chain[out.def_index].tolist() == ["B"] * 8 + ["A"] * 8


@pytest.mark.parametrize(
  ("chain_map", "message"),
  [({"A": "Z"}, "'Z'"), ({"Q": "A"}, "'Q'"), ({"A": "B", "B": "B"}, "same deformed chain")],
)
def test_unusable_chain_map_is_refused(tmp_path: Path, chain_map: dict, message: str) -> None:
  chains = (_chain(chain="A"), _chain(chain="B", shift=(40, 0, 0)))
  ref, other = _table(tmp_path, "ref", *chains), _table(tmp_path, "def", *chains)
  with pytest.raises(ValueError, match=message):
    match_sites(ref, other, chain_map=chain_map)


def test_files_without_a_common_chain_are_refused(tmp_path: Path) -> None:
  ref = _table(tmp_path, "ref", _chain(chain="A"))
  other = _table(tmp_path, "def", _chain(chain="B"))
  with pytest.raises(ValueError, match="no site matches"):
    match_sites(ref, other)
