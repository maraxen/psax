"""Requests that must be refused, sites that must be marked, matches that must be warned about."""

import gzip
import warnings
from pathlib import Path

import numpy as np
import pytest
import typer.testing

from checks import assert_close
from psax.cli.main import app
from psax.core.deformation import deformation_gradient_per_site
from psax.diagnostics import PSAWarning
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.run.pipeline import (
  run_pairwise_psa,
  run_pairwise_psa_batched_shared_graph,
  run_pairwise_psa_from_structures,
)
from psax.stablehlo import export_strain_pipeline
from psax.weights.pairwise import minimal_knn_weights
from structure_files import atom_line, backbone_xyz, chain_text, rotation

pytestmark = pytest.mark.unit

_NAMES = ["ALA", "GLY", "SER", "TRP", "LYS", "GLU", "PHE", "CYS", "HIS", "ILE", "LEU", "MET"]


def _points(n: int = 12) -> np.ndarray:
  return np.random.default_rng(3).uniform(0.0, 10.0, size=(n, 3))


def _write(tmp_path: Path, name: str, *chains: str) -> str:
  path = tmp_path / name
  path.write_text("".join(chains))
  return str(path)


def _chain(names=_NAMES, *, chain="A", numbers=None, shift=(0.0, 0.0, 0.0), omit=frozenset()) -> str:
  return chain_text(
    backbone_xyz(len(names), shift=shift), chain=chain, res_names=list(names), numbers=numbers, omit=omit
  )


def _two_chains(tmp_path: Path) -> str:
  return _write(tmp_path, "two.pdb", _chain(), _chain(chain="B", shift=(40.0, 0.0, 0.0)))


# --- chains of load_structure ----------------------------------------------------------


def test_load_structure_takes_chain_names_or_indices(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure

  path = _two_chains(tmp_path)
  by_name = load_structure(path, chains=["B"])
  assert_close(by_name.chain_id, np.full(12, "B"))
  assert_close(by_name.coordinates, load_structure(path, chains=[1]).coordinates)


@pytest.mark.parametrize("chains", [["C"], [7], ["A", 1], []])
def test_load_structure_refuses_chains_that_give_nothing(tmp_path: Path, chains: list) -> None:
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure

  with pytest.raises(ValueError, match="chain"):
    load_structure(_two_chains(tmp_path), chains=chains)


def test_load_structure_refuses_a_file_where_no_residue_has_the_atoms(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure

  path = _write(tmp_path, "noca.pdb", _chain(omit={(r, "CA") for r in range(12)}))
  with pytest.raises(ValueError, match="no residue"):
    load_structure(path)


# --- chain_map -------------------------------------------------------------------------


@pytest.mark.parametrize("pairing", ["sequence", "position"])
@pytest.mark.parametrize(
  ("chains", "chain_map"),
  [(["A"], {"B": "A"}), (["A"], {"Z": "Q"}), (None, {"Z": "A"}), (None, {"A": "Q"}), (None, {"A": "B", "B": "B"})],
)
def test_unusable_chain_map_is_refused(tmp_path: Path, chains, chain_map: dict, pairing: str) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  with pytest.raises(ValueError, match="chain"):
    run_pairwise_psa_from_structures(path, path, chains=chains, chain_map=chain_map, pairing=pairing)


# --- nothing to compute ----------------------------------------------------------------


@pytest.mark.parametrize(
  "options",
  [
    {"weights": "intersect", "radius": -1.0},
    {"weights": "union", "radius": 1e-6},
    {"weights": "minimal", "neighbors": 0},
    {"weight_matrix": np.zeros((12, 12))},
  ],
)
def test_a_request_without_any_neighbours_is_refused(options: dict) -> None:
  x = _points()
  with pytest.raises(ValueError, match="neighbour"):
    run_pairwise_psa(x, x, **options)


def test_a_request_without_sites_is_refused() -> None:
  with pytest.raises(ValueError, match="no sites"):
    run_pairwise_psa(np.empty((0, 3)), np.empty((0, 3)))
  w = 1.0 - np.eye(12)
  for shape in ((0, 12, 3), (2, 0, 3)):
    with pytest.raises(ValueError, match="no sites"):
      run_pairwise_psa_batched_shared_graph(np.empty(shape), np.empty(shape), weight_matrix=w[: shape[1], : shape[1]])


def test_batched_and_kernel_entries_refuse_an_empty_graph() -> None:
  x = _points()
  with pytest.raises(ValueError, match="neighbour"):
    run_pairwise_psa_batched_shared_graph(x[None], x[None], weight_matrix=np.zeros((12, 12)))
  with pytest.raises(ValueError, match="neighbour"):
    edges_from_dense_weight_matrix(np.eye(12))
  none = np.empty(0, dtype=np.int32)
  with pytest.raises(ValueError, match="neighbour"):
    deformation_gradient_per_site(x, x, none, none, np.empty(0))


def _empty_requests():
  from psax import batch

  x = _points(4)
  i, j, w = np.array([0, 1], np.int32), np.array([1, 0], np.int32), np.ones(2)
  no_sites, no_pairs = np.empty((0, 3)), np.empty((0, 4, 3))
  return {
    "kernel N=0": lambda: deformation_gradient_per_site(no_sites, no_sites, i, j, w),
    "pairs B=0": lambda: batch.deformation_gradient_per_site_vmap_pairs(no_pairs, no_pairs, i, j, w),
    "pairs N=0": lambda: batch.deformation_gradient_per_site_vmap_pairs(
      np.empty((2, 0, 3)), np.empty((2, 0, 3)), i, j, w
    ),
    "grid B=0": lambda: batch.deformation_gradient_per_site_grid_ref_design(no_pairs, x[None], i, j, w),
    "per pair B=0": lambda: batch.deformation_gradient_per_site_batched_edges(
      no_pairs, no_pairs, np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2))
    ),
    "minimal k=0": lambda: minimal_knn_weights(x, 0),
    "export N=0": lambda: export_strain_pipeline(0, 4),
    "export E=0": lambda: export_strain_pipeline(4, 0),
  }


@pytest.mark.parametrize(
  "request_name",
  ["kernel N=0", "pairs B=0", "pairs N=0", "grid B=0", "per pair B=0", "minimal k=0", "export N=0", "export E=0"],
)
def test_the_other_entries_refuse_empty_requests(request_name: str) -> None:
  with pytest.raises(ValueError, match="no sites|no pairs|neighbour"):
    _empty_requests()[request_name]()


@pytest.mark.parametrize(("sites", "edges"), [("0", "4"), ("4", "0")])
def test_cli_refuses_an_empty_export(tmp_path: Path, sites: str, edges: str) -> None:
  out = tmp_path / "x.bin"
  result = typer.testing.CliRunner().invoke(
    app, ["emit-stablehlo", "--n", sites, "--edges", edges, "--out", str(out)]
  )
  assert result.exit_code == 1
  assert isinstance(result.exception, SystemExit)
  assert "at least one" in result.output
  assert not out.exists()


def test_cli_refuses_a_request_without_neighbours(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  result = typer.testing.CliRunner().invoke(app, ["run", path, path, "--radius", "0.01"])
  assert result.exit_code == 1
  assert "neighbour" in result.output


# --- sites whose neighbours do not determine F -----------------------------------------


def _star(neighbours) -> tuple[np.ndarray, np.ndarray]:
  """Site 0 at the origin with the given neighbours; only site 0 has edges."""
  x = np.concatenate([np.zeros((1, 3)), np.asarray(neighbours, dtype=float)])
  w = np.zeros((len(x), len(x)))
  w[0, 1:] = 1.0
  return x, w


_TILT = rotation((1.0, 2.0, 0.5), 37.0)


@pytest.mark.parametrize(
  ("neighbours", "marked"),
  [
    (np.array([[3.8, 0, 0], [0, 3.8, 0]]) @ _TILT.T, True),
    (np.round(np.array([[3, 0, 0], [0, 3, 0], [-3, 1, 0], [2, -4, 0]]) @ _TILT.T, 3), True),
    (np.array([[3.0, 0, 0], [0, 3, 0], [0, 0, 3]]) @ _TILT.T, False),
    (np.array([[3.0, 0, 0], [0, 3, 0], [0, 0, 0.3]]) @ _TILT.T, False),
  ],
  ids=["two neighbours", "coplanar to 0.001", "three axes", "flat but determined"],
)
@pytest.mark.parametrize("x64", [False, True])
def test_rank_deficient_sites_are_marked(neighbours, marked: bool, x64: bool) -> None:
  import jax

  previous = jax.config.jax_enable_x64
  jax.config.update("jax_enable_x64", x64)
  try:
    x, w = _star(neighbours)
    with pytest.warns(PSAWarning, match="rank-deficient"):
      out = run_pairwise_psa(x, x, weight_matrix=w)
  finally:
    jax.config.update("jax_enable_x64", previous)
  # The neighbours themselves have no edges, so they are always marked.
  assert_close(out.rank_deficient, np.array([marked] + [True] * len(neighbours)))


def test_one_warning_with_the_count_and_unchanged_numbers() -> None:
  x = np.concatenate([_points(), [[500.0, 0.0, 0.0]]])
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = run_pairwise_psa(x, x * 1.01, weights="intersect", radius=30.0)
  ours = [w for w in caught if issubclass(w.category, PSAWarning)]
  assert len(ours) == 1
  assert str(ours[0].message).startswith("1 of 13 sites")
  assert_close(out.rank_deficient, np.array([False] * 12 + [True]))
  ei, ej, ew = out.edges_i, out.edges_j, out.edge_weights
  kernel = deformation_gradient_per_site(out.x_ref, out.x_def, ei, ej, ew)
  f, expected = np.asarray(out.deformation_gradient), np.asarray(kernel)
  assert np.isnan(f[-1]).all()  # the isolated site keeps what the solver gives
  assert np.isnan(expected[-1]).all()
  assert_close(f[:-1], expected[:-1])


def test_a_determined_structure_raises_no_warning() -> None:
  x = _points()
  with warnings.catch_warnings():
    warnings.simplefilter("error", PSAWarning)
    out = run_pairwise_psa(x, x, weights="intersect", radius=30.0)
  assert_close(out.rank_deficient, np.zeros(12, dtype=bool))


def test_batched_results_are_marked_per_pair() -> None:
  x, w = _star(np.array([[3.0, 0, 0], [0, 3, 0], [0, 0, 3]]))
  flat = x.copy()
  flat[3] = (3.0, 3.0, 0.0)
  both = np.stack([x, flat])
  with pytest.warns(PSAWarning, match="7 of 8"):
    out = run_pairwise_psa_batched_shared_graph(both, both, weight_matrix=w)
  assert_close(out.rank_deficient, np.array([[False, True, True, True], [True] * 4]))


def test_cli_reports_and_writes_the_mark(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  out = tmp_path / "out.npz"
  result = typer.testing.CliRunner().invoke(
    app, ["run", path, path, "--weights", "minimal", "--neighbors", "2", "--out", str(out)]
  )
  assert result.exit_code == 0, result.output
  assert result.output.count("rank-deficient") == 1
  with np.load(out) as data:
    assert_close(data["rank_deficient"], np.ones(24, dtype=bool))


# --- tracing ---------------------------------------------------------------------------


def _traced_cases():
  import jax

  x = _points().astype(np.float32)
  y = x * np.float32(1.02)
  w = 1.0 - np.eye(12)

  def single(a, b, **options):
    return run_pairwise_psa(a, b, weight_matrix=w, **options)

  def batched(a, b):
    return run_pairwise_psa_batched_shared_graph(a, b, weight_matrix=w)

  def both(fn, a, b):
    out = jax.jit(lambda p, q: (fn(p, q).deformation_gradient, fn(p, q).rank_deficient))(a, b)
    return out, fn(a, b)

  def deformed_only(fn, a, b, **options):
    traced = jax.jit(lambda q: (fn(a, q, **options).deformation_gradient, fn(a, q, **options).rank_deficient))
    return traced(b), fn(a, b, **options)

  return {
    "single, both traced": lambda: both(single, x, y),
    "single, deformed traced": lambda: deformed_only(single, x, y),
    "single, aligned": lambda: deformed_only(single, x, y, align_kabsch=True),
    "batched, both traced": lambda: both(batched, x[None], y[None]),
    "batched, deformed traced": lambda: deformed_only(batched, x[None], y[None]),
  }


@pytest.mark.parametrize(
  "case",
  [
    "single, both traced",
    "single, deformed traced",
    "single, aligned",
    "batched, both traced",
    "batched, deformed traced",
  ],
)
def test_the_array_functions_still_trace_under_jit(case: str) -> None:
  (f, marked), plain = _traced_cases()[case]()
  assert_close(f, plain.deformation_gradient, atol=1e-5)
  assert_close(marked, plain.rank_deficient)


def test_marks_are_also_computed_for_a_traced_reference() -> None:
  import jax

  x, w = _star(np.array([[3.0, 0, 0], [0, 3, 0], [0, 0, 3]]))
  marked = jax.jit(lambda a: run_pairwise_psa(a, a, weight_matrix=w).rank_deficient)(x.astype(np.float32))
  assert_close(marked, np.array([False, True, True, True]))


def test_a_site_with_a_coordinate_that_is_not_finite_is_marked() -> None:
  x = _points()
  x[0, 0] = np.nan
  with pytest.warns(PSAWarning, match="12 of 12"):
    out = run_pairwise_psa(x, x, weight_matrix=1.0 - np.eye(12))
  assert_close(out.rank_deficient, np.ones(12, dtype=bool))


# --- matches that may be wrong ---------------------------------------------------------


def _match(tmp_path: Path, ref: str, other: str):
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  from psax.alignment.matching import match_sites
  from psax.io.sites import load_sites

  tables = [load_sites(_write(tmp_path, name, text)) for name, text in (("r.pdb", ref), ("d.pdb", other))]
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    matched = match_sites(*tables)
  return tables, matched, [str(w.message) for w in caught if issubclass(w.category, PSAWarning)]


def test_a_pair_far_from_the_rest_of_the_alignment_is_warned_about(tmp_path: Path) -> None:
  names = [*_NAMES[:11], "GLY"]
  names[5] = "GLY"
  (ref, other), matched, messages = _match(tmp_path, _chain(names), _chain(names[:6]))
  assert_close(ref.number[matched.ref_index], np.array([1, 2, 3, 4, 5, 12]))
  assert_close(other.number[matched.def_index], np.array([1, 2, 3, 4, 5, 6]))
  assert len(messages) == 1
  assert "A:GLY12 with A:GLY6" in messages[0]


def test_numbering_that_mostly_has_no_common_offset_is_warned_about(tmp_path: Path) -> None:
  numbers = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78]
  _, _, messages = _match(tmp_path, _chain(), _chain(numbers=numbers))
  assert len(messages) == 1
  assert "offset" in messages[0]


@pytest.mark.parametrize(
  "other",
  [
    _chain(numbers=list(range(101, 113))),
    _chain(_NAMES[3:], numbers=list(range(4, 13))),
    _chain(omit={(5, "CA")}),
    _chain([*_NAMES[:4], *_NAMES[6:]]),
  ],
  ids=["renumbered", "truncated at the start", "missing atom", "internal gap"],
)
def test_ordinary_differences_raise_no_warning(tmp_path: Path, other: str) -> None:
  _, _, messages = _match(tmp_path, _chain(), other)
  assert messages == []


# --- defaults --------------------------------------------------------------------------


def test_arrays_default_to_intersect_at_6() -> None:
  x = _points()
  y = x * 1.05
  default = run_pairwise_psa(x, y)
  named = run_pairwise_psa(x, y, weights="intersect", radius=6.0)
  assert_close(default.edges_i, named.edges_i)
  assert_close(default.edges_j, named.edges_j)
  assert_close(default.edge_weights, named.edge_weights)
  assert_close(run_pairwise_psa(x, y, radius=8.0).edges_i, run_pairwise_psa(x, y, weights="intersect", radius=8.0).edges_i)


def test_a_radius_of_linear_weights_alone_names_the_way_to_them() -> None:
  x = _points()
  with pytest.raises(ValueError, match="--weights linear"):
    run_pairwise_psa(x, x, r_inner=6.0, r_outer=8.0)


# --- files that are not read ------------------------------------------------------------


def test_water_is_not_counted_as_a_dropped_residue(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  from psax.io.sites import load_sites

  water = "".join(
    atom_line(900 + i, "O", "HOH", "A", 500 + i, (30.0 + 3 * i, 0.0, 0.0), record="HETATM") for i in range(3)
  )
  path = _write(tmp_path, "w.pdb", _chain(), water)
  for residues in ("psa", "any_with_ca"):
    table = load_sites(path, residues=residues)
    assert table.dropped == ()
    assert len(table) == 12


@pytest.mark.parametrize("name", ["gone.pdb", "gone.cif"])
def test_cli_names_a_missing_file_without_a_traceback(tmp_path: Path, name: str) -> None:
  pytest.importorskip("proxide")
  path = _two_chains(tmp_path)
  missing = str(tmp_path / name)
  runner = typer.testing.CliRunner()
  for args in ([missing, path], [path, missing]):
    result = runner.invoke(app, ["run", *args])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert name in result.output


def test_cli_names_a_missing_template_without_a_traceback(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  runner = typer.testing.CliRunner()
  gone, out = str(tmp_path / "gone.pdb"), str(tmp_path / "out.pdb")
  for args in (
    ["run", path, path, "--bfactors-out", out, "--template-pdb", gone],
    ["export", gone, out, "--values", "1.0"],
  ):
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "gone.pdb" in result.output
    assert not Path(out).exists()


def test_cli_refuses_a_compressed_template(tmp_path: Path) -> None:
  """A .gz template is refused by both commands and nothing is written."""
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  packed = tmp_path / "t.pdb.gz"
  packed.write_bytes(gzip.compress(_chain().encode()))
  out = tmp_path / "out.pdb"
  runner = typer.testing.CliRunner()
  for args in (
    ["run", path, path, "--bfactors-out", str(out), "--template-pdb", str(packed)],
    ["export", str(packed), str(out), "--values", "1.0"],
  ):
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "decompress" in result.output
    assert not out.exists()


@pytest.mark.parametrize("name", ["x.pdb.gz", "x.cif.gz"])
@pytest.mark.parametrize("reader", ["sites", "structure"])
def test_compressed_files_are_refused_by_name(tmp_path: Path, name: str, reader: str) -> None:
  pytest.importorskip("proxide")
  from psax.io.loading import load_structure
  from psax.io.sites import load_sites

  path = tmp_path / name
  path.write_bytes(gzip.compress(_chain().encode()))
  with pytest.raises(ValueError, match="decompress"):
    (load_sites if reader == "sites" else load_structure)(str(path))


def test_files_default_to_intersect_at_6_and_linear_is_chosen_by_name(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  ref = _write(tmp_path, "r.pdb", _chain())
  other = _write(tmp_path, "d.pdb", chain_text(backbone_xyz(12) * 1.02, res_names=_NAMES))
  default = run_pairwise_psa_from_structures(ref, other)
  named = run_pairwise_psa_from_structures(ref, other, weights="intersect", radius=6.0)
  assert_close(default.edges_i, named.edges_i)
  assert_close(default.edge_weights, named.edge_weights)
  linear = run_pairwise_psa_from_structures(ref, other, weights="linear")
  assert len(linear.edges_i) > len(default.edges_i)
  given = run_pairwise_psa_from_structures(ref, other, weight_matrix=1.0 - np.eye(12))
  assert len(given.edges_i) == 12 * 11

  cli = typer.testing.CliRunner()
  out = tmp_path / "o.npz"
  result = cli.invoke(app, ["run", ref, other, "--out", str(out)])
  assert result.exit_code == 0, result.output
  with np.load(out) as data:
    assert_close(data["edges_j"], named.edges_j)


@pytest.mark.parametrize(
  "options",
  [
    {"weights": "intersect", "r_inner": 6.0},
    {"weights": "linear", "radius": 6.0},
    {"weights": "minimal", "radius": 6.0},
    {"weights": "union", "neighbors": 3},
    {"weight_matrix": 1.0 - np.eye(12), "weights": "linear"},
    {"weight_matrix": 1.0 - np.eye(12), "radius": 6.0},
  ],
)
def test_a_setting_that_would_be_ignored_is_refused(options: dict) -> None:
  x = _points()
  with pytest.raises(ValueError, match="weight"):
    run_pairwise_psa(x, x, **options)


def test_old_radius_options_do_not_silently_mean_intersect(tmp_path: Path) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  path = _two_chains(tmp_path)
  result = typer.testing.CliRunner().invoke(app, ["run", path, path, "--r-inner", "6", "--r-outer", "8"])
  assert result.exit_code == 1
  assert "r_inner" in result.output
