"""From two files to every per-site quantity, with labels and a choice of weights."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import typer.testing

from psax.cli.main import app
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.run.pipeline import (
  run_pairwise_psa,
  run_pairwise_psa_batched_shared_graph,
  run_pairwise_psa_from_structures,
)
from psax.weights.pairwise import minimal_knn_weights
from structure_files import backbone_xyz, chain_text, rotation
from checks import assert_close

pytestmark = pytest.mark.unit

_QUANTITIES = (
  "deformation_gradient",
  "green_lagrange_strain",
  "principal_strain_eigenvalues",
  "squared_stretches",
  "rotation_angle",
  "rotation_axis",
  "energy_density",
  "edges_i",
  "edges_j",
  "edge_weights",
)


def _points(n: int = 20) -> np.ndarray:
  return np.random.default_rng(3).uniform(0.0, 10.0, size=(n, 3))


def test_rotation_stretch_and_energy_of_a_known_deformation() -> None:
  x = _points()
  turn = rotation((0.0, 0.0, 1.0), 30.0)
  stretch = np.diag([1.1, 1.0, 1.0])
  out = run_pairwise_psa(x, x @ (turn @ stretch).T, weights="intersect", radius=20.0)
  assert_close(out.squared_stretches, np.tile([1.0, 1.0, 1.21], (20, 1)), rtol=1e-7, atol=1e-9)
  assert_close(out.rotation_angle, np.full(20, np.radians(30.0)), rtol=1e-7, atol=1e-9)
  assert_close(out.rotation_axis, np.tile([0.0, 0.0, 1.0], (20, 1)), rtol=1e-7, atol=1e-9)
  gamma = (1.21 - 1.0) / 2.0
  assert_close(out.energy_density, np.full(20, (7.30e7 / 2 + 3.76e7) * gamma**2), rtol=1e-9)


@pytest.mark.parametrize(
  ("options", "n_edges"),
  [
    ({"weights": "intersect", "radius": 100.0}, 20 * 19),
    ({"weights": "union", "radius": 100.0}, 20 * 19),
    ({"weights": "minimal", "neighbors": 4}, 20 * 4),
    ({"weights": "linear", "r_inner": 100.0, "r_outer": 101.0}, 20 * 19),
  ],
)
def test_each_weight_method_can_be_chosen(options: dict, n_edges: int) -> None:
  x = _points()
  out = run_pairwise_psa(x, x * 1.01, **options)
  assert len(out.edges_i) == len(out.edges_j) == len(out.edge_weights) == n_edges


def test_unknown_weight_method_and_conflicting_matrix_are_refused() -> None:
  x = _points()
  with pytest.raises(ValueError, match="weights"):
    run_pairwise_psa(x, x, weights="gaussian")
  with pytest.raises(ValueError, match="weight_matrix"):
    run_pairwise_psa(x, x, weights="union", weight_matrix=np.ones((20, 20)))


def test_an_isolated_site_does_not_spoil_the_others() -> None:
  x = np.concatenate([_points(), [[500.0, 0.0, 0.0]]])
  out = run_pairwise_psa(x, x, weights="intersect", radius=30.0)
  assert not np.isfinite(np.asarray(out.deformation_gradient[-1])).all()
  assert_close(out.rotation_angle[:-1], np.zeros(20), rtol=1e-7, atol=1e-6)
  assert_close(out.squared_stretches[:-1], np.ones((20, 3)), rtol=1e-7, atol=1e-9)


def test_batched_pairs_give_what_single_pairs_give() -> None:
  x = _points()
  moved = np.stack([x * 1.05, x @ rotation((0.0, 1.0, 0.0), 10.0).T])
  w = 1.0 - np.eye(20)
  batch = run_pairwise_psa_batched_shared_graph(np.stack([x, x]), moved, weight_matrix=w)
  for b in range(2):
    single = run_pairwise_psa(x, moved[b], weight_matrix=w)
    for name, value in single.as_numpy_dict().items():
      together = batch.as_numpy_dict()[name]
      together = together if name.startswith("edge") else together[b]
      assert_close(together, value, rtol=1e-7, atol=1e-9, err_msg=name)


def test_edges_keep_row_major_order() -> None:
  w = np.random.default_rng(0).uniform(-0.5, 1.0, size=(7, 7)).clip(0.0)  # about a third zero
  expected = [(i, j, w[i, j]) for i in range(7) for j in range(7) if i != j and w[i, j] > 0]
  i, j, value = edges_from_dense_weight_matrix(w)
  assert np.asarray(i).tolist() == [e[0] for e in expected]
  assert np.asarray(j).tolist() == [e[1] for e in expected]
  assert_close(np.asarray(value), jnp.asarray([e[2] for e in expected]))


def test_minimal_weights_take_one_neighbour_per_distance_by_default() -> None:
  x = np.array([[0.0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 2, 0], [0, 0, 3]])
  assert np.flatnonzero(minimal_knn_weights(x, 3)[0]).tolist() == [1, 3, 4]
  assert np.flatnonzero(minimal_knn_weights(x, 3, ties="index")[0]).tolist() == [1, 2, 3]


def _two_files(tmp_path: Path) -> tuple[str, str]:
  xyz = backbone_xyz(8)
  moved = xyz @ rotation((1.0, 1.0, 0.0), 25.0).T
  ref, dfm = tmp_path / "ref.pdb", tmp_path / "def.pdb"
  ref.write_text(chain_text(xyz, chain="A"))
  dfm.write_text(chain_text(moved[1:], chain="B", numbers=list(range(12, 19))))
  return str(ref), str(dfm)


def test_files_give_every_quantity_with_labels(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  ref, dfm = _two_files(tmp_path)
  out = run_pairwise_psa_from_structures(ref, dfm, chain_map={"A": "B"}, weights="intersect", radius=30.0)
  arrays = out.as_numpy_dict()
  assert set(_QUANTITIES) <= set(arrays)
  assert arrays["ref_number"].tolist() == [2, 3, 4, 5, 6, 7, 8]
  assert arrays["def_number"].tolist() == [12, 13, 14, 15, 16, 17, 18]
  assert arrays["ref_chain"].tolist() == ["A"] * 7
  assert arrays["def_chain"].tolist() == ["B"] * 7
  assert arrays["ref_atom_name"].tolist() == ["CA"] * 7
  assert all(a.dtype != object for a in arrays.values())
  assert_close(arrays["rotation_angle"], np.full(7, np.radians(25.0)), rtol=1e-7, atol=2e-3)
  assert out.chain_pairs == (("A", "B"),)


def test_files_are_computed_in_float64_when_it_is_enabled(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  from psax.io.sites import load_sites

  ref, dfm = _two_files(tmp_path)
  out = run_pairwise_psa_from_structures(ref, dfm, chain_map={"A": "B"}, radius=30.0, weights="intersect")
  assert out.x_ref.dtype == out.x_def.dtype == np.float64
  wide = [load_sites(p).coords.astype(np.float64) for p in (ref, dfm)]
  direct = run_pairwise_psa(wide[0][1:], wide[1], radius=30.0, weights="intersect")
  assert_close(out.deformation_gradient, direct.deformation_gradient)


def test_position_pairing_compares_atom_identities(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  ref, dfm = tmp_path / "ref.pdb", tmp_path / "def.pdb"
  ref.write_text(chain_text(backbone_xyz(6)))
  dfm.write_text(chain_text(backbone_xyz(6), omit={(2, "N")}))
  with pytest.raises(ValueError, match="same number of"):
    run_pairwise_psa_from_structures(
      str(ref), str(dfm), pairing="position", selection="backbone"
    )


def test_cli_writes_labelled_quantities(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  ref, dfm = _two_files(tmp_path)
  out = tmp_path / "out.npz"
  result = typer.testing.CliRunner().invoke(
    app,
    ["run", ref, dfm, "--chain-map", "A=B", "--weights", "intersect", "--radius", "30", "--out", str(out)],
  )
  assert result.exit_code == 0, result.output
  with np.load(out) as data:
    assert set(_QUANTITIES) <= set(data.files)
    assert data["def_number"].tolist() == [12, 13, 14, 15, 16, 17, 18]


def test_cli_refuses_bfactors_that_would_land_on_other_residues(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  ref, dfm = _two_files(tmp_path)
  runner = typer.testing.CliRunner()
  common = ["--chain-map", "A=B", "--weights", "intersect", "--radius", "30"]
  target = tmp_path / "b.pdb"
  result = runner.invoke(app, ["run", ref, dfm, *common, "--bfactors-out", str(target), "--template-pdb", ref])
  assert result.exit_code == 1
  assert "CA records" in result.output
  assert not target.exists()

  trimmed = tmp_path / "sites.pdb"
  trimmed.write_text("".join(line for line in Path(ref).read_text().splitlines(True) if line[22:26].strip() != "1"))
  result = runner.invoke(app, ["run", ref, dfm, *common, "--bfactors-out", str(target), "--template-pdb", str(trimmed)])
  assert result.exit_code == 0, result.output
  assert target.exists()
