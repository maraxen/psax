"""Inputs that used to give wrong numbers: superposition, missing atoms, models, pairing."""

from pathlib import Path

import numpy as np
import pytest

from psax.run.pipeline import run_pairwise_psa, run_pairwise_psa_batched_shared_graph
from structure_files import backbone_xyz, chain_text, rotation, write_models
from checks import assert_all, assert_close

pytestmark = pytest.mark.unit


def _rigid_pair() -> tuple[np.ndarray, np.ndarray]:
  x_ref = np.random.default_rng(1).standard_normal((12, 3)) * 4.0
  x_def = x_ref @ rotation((1.0, 2.0, 3.0), 40.0).T + np.array([3.0, -1.0, 2.0])
  return x_ref, x_def


def test_superposition_moves_deformed_onto_reference() -> None:
  x_ref, x_def = _rigid_pair()
  out = run_pairwise_psa(x_ref, x_def, align_kabsch=True, weights="linear", r_inner=20.0, r_outer=30.0)
  assert_close(out.x_def, x_ref, rtol=1e-7, atol=1e-9)
  assert_close(out.deformation_gradient, np.broadcast_to(np.eye(3), (12, 3, 3)), rtol=1e-7, atol=1e-9)


def test_batched_superposition_moves_deformed_onto_reference() -> None:
  x_ref, x_def = _rigid_pair()
  w = 1.0 - np.eye(12)
  out = run_pairwise_psa_batched_shared_graph(x_ref[None], x_def[None], weight_matrix=w, align_kabsch=True)
  assert_close(out.x_def[0], x_ref, rtol=1e-7, atol=1e-9)


@pytest.fixture
def loader():
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure

  return load_structure


def test_residue_without_the_selected_atom_is_not_a_site(loader, tmp_path: Path) -> None:
  path = tmp_path / "miss.pdb"
  path.write_text(chain_text(backbone_xyz(6), omit={(2, "CA")}))
  out = loader(str(path))
  assert out.coordinates.shape == (5, 3)
  assert np.asarray(out.residue_index).tolist() == [1, 2, 4, 5, 6]
  assert_all(np.asarray(out.mask) > 0)


def test_backbone_mean_needs_all_four_atoms(loader, tmp_path: Path) -> None:
  path = tmp_path / "miss.pdb"
  path.write_text(chain_text(backbone_xyz(6), omit={(2, "O")}))
  out = loader(str(path), selection="backbone")
  assert np.asarray(out.residue_index).tolist() == [1, 2, 4, 5, 6]


@pytest.mark.parametrize("second_length", [6, 4])
def test_file_with_several_models_loads_one(loader, tmp_path: Path, second_length: int) -> None:
  first, second = backbone_xyz(6), backbone_xyz(second_length, shift=(0.0, 5.0, 0.0))
  path = write_models(tmp_path / "two.pdb", [chain_text(first), chain_text(second)])
  assert_close(loader(str(path)).coordinates, first[:, 1], rtol=1e-7, atol=1e-3)
  assert_close(loader(str(path), model=1).coordinates, second[:, 1], rtol=1e-7, atol=1e-3)


def test_model_outside_the_file_is_refused(loader, tmp_path: Path) -> None:
  path = write_models(tmp_path / "two.pdb", [chain_text(backbone_xyz(3))] * 2)
  with pytest.raises(ValueError, match="model 2"):
    loader(str(path), model=2)


@pytest.mark.parametrize(
  "change",
  [{"numbers": [1, 2, 3, 5, 6, 7]}, {"chain": "B"}],
  ids=["numbering", "chain name"],
)
def test_pairing_by_position_refuses_different_identities(loader, tmp_path: Path, change: dict) -> None:
  from psax.run.pipeline import run_pairwise_psa_from_structures

  ref, dfm = tmp_path / "ref.pdb", tmp_path / "def.pdb"
  ref.write_text(chain_text(backbone_xyz(6)))
  dfm.write_text(chain_text(backbone_xyz(6), **change))
  with pytest.raises(ValueError, match="not the same residue"):
    run_pairwise_psa_from_structures(str(ref), str(dfm), pairing="position")
