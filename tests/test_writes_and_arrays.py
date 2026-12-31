"""Writes that would lose a value, and array arguments that would be used wrongly."""

import gzip
from pathlib import Path

import numpy as np
import pytest
import typer.testing

from checks import assert_close
from psax.cli.main import app
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.io.export import write_pdb_bfactors_per_residue
from psax.run.pipeline import run_pairwise_psa, run_pairwise_psa_batched_shared_graph
from psax.weights.pairwise import linear_decay_weights
from structure_files import backbone_xyz, chain_text, mmcif_models, write_models

pytestmark = pytest.mark.unit

_RES = 6


def _template(tmp_path: Path, name: str = "t.pdb", content: bytes | None = None) -> Path:
  path = tmp_path / name
  path.write_bytes(chain_text(backbone_xyz(_RES)).encode() if content is None else content)
  return path


def _cli(*args: object):
  return typer.testing.CliRunner().invoke(app, [str(a) for a in args])


def _refused(result, *words: str) -> None:
  assert result.exit_code != 0, result.output
  assert isinstance(result.exception, SystemExit), repr(result.exception)
  assert len(result.output.strip().splitlines()) == 1, result.output
  for word in words:
    assert word in result.output


_SIX = "1,2,3,4,5,6"


@pytest.mark.parametrize(
  ("content", "values", "word"),
  [
    (b"", _SIX, "no atom"),
    (b"REMARK nothing here\n", _SIX, "no atom"),
    (mmcif_models([backbone_xyz(_RES)]).encode(), _SIX, "mmCIF"),
    (None, "1,2,3,4,5,6,7", "7 values"),
    (gzip.compress(b"ATOM"), _SIX, "not a text"),
    (b"\x00\xff\xfe\x80 binary", _SIX, "not a text"),
    (None, "1,two", "number"),
    (None, "", "no values"),
    (None, "1,nan", "finite"),
    (None, "1,inf", "finite"),
    (None, "1234567", "columns"),
  ],
)
def test_export_refuses_what_it_cannot_write(tmp_path: Path, content: bytes | None, values: str, word: str) -> None:
  template = _template(tmp_path, content=content)
  out = tmp_path / "out.pdb"
  _refused(_cli("export", template, out, "--values", values), word)
  assert not out.exists()


def test_export_refuses_an_atom_name_that_matches_nothing(tmp_path: Path) -> None:
  out = tmp_path / "out.pdb"
  _refused(_cli("export", _template(tmp_path), out, "--values", "1", "--atom-name", "CB"), "CB")
  assert not out.exists()


@pytest.mark.parametrize("content", [b"1\ntwo\n", b"\x00\xff\xfe\x80"])
def test_export_refuses_a_bad_values_file(tmp_path: Path, content: bytes) -> None:
  values = tmp_path / "v.txt"
  values.write_bytes(content)
  out = tmp_path / "out.pdb"
  _refused(_cli("export", _template(tmp_path), out, "--values-file", values))
  assert not out.exists()


def test_export_says_when_atoms_keep_their_old_value(tmp_path: Path) -> None:
  result = _cli("export", _template(tmp_path), tmp_path / "out.pdb", "--values", "1,2")
  assert result.exit_code == 0, result.output
  assert "4 " in result.output


def test_export_drops_decimals_before_it_drops_a_value(tmp_path: Path) -> None:
  out = tmp_path / "o.pdb"
  result = _cli("export", _template(tmp_path), out, "--values", "2806.59,12345.6,999999,1.5,-9999,0")
  assert result.exit_code == 0, result.output
  fields = [line[60:66] for line in out.read_text().splitlines() if line[12:16].strip() == "CA"]
  assert fields == ["2806.6", " 12346", "999999", "  1.50", " -9999", "  0.00"]


def test_export_does_not_need_integer_residue_numbers(tmp_path: Path) -> None:
  text = chain_text(backbone_xyz(_RES)).replace("A   1 ", "A A00 ")
  result = _cli("export", _template(tmp_path, content=text.encode()), tmp_path / "o.pdb", "--values", _SIX)
  assert result.exit_code == 0, result.output
  assert result.exception is None


@pytest.mark.parametrize("where", ["gone/out.pdb", ""])
def test_export_refuses_an_output_that_cannot_be_written(tmp_path: Path, where: str) -> None:
  _refused(_cli("export", _template(tmp_path), tmp_path / where, "--values", _SIX))


@pytest.mark.parametrize("option", ["--out", "--bfactors-out"])
@pytest.mark.parametrize("where", ["gone/o", ""])
def test_run_checks_the_output_before_computing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, where: str
) -> None:
  pytest.importorskip("proxide")
  template = _template(tmp_path)

  def never(*args, **kwargs):
    raise AssertionError("computed before the output was checked")

  monkeypatch.setattr("psax.cli.main.run_pairwise_psa_from_structures", never)
  extra = ["--template-pdb", template] if option == "--bfactors-out" else []
  _refused(_cli("run", template, template, option, tmp_path / where, *extra))


@pytest.mark.parametrize("content", [b"", mmcif_models([backbone_xyz(_RES)]).encode(), b"\x00\xff\xfe\x80"])
def test_run_checks_the_template_before_computing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
  pytest.importorskip("proxide")
  path = _template(tmp_path)
  template = _template(tmp_path, "bad.pdb", content)
  monkeypatch.setattr("psax.cli.main.run_pairwise_psa_from_structures", None)
  _refused(_cli("run", path, path, "--bfactors-out", tmp_path / "o.pdb", "--template-pdb", template))


def test_emit_stablehlo_refuses_a_missing_folder(tmp_path: Path) -> None:
  _refused(_cli("emit-stablehlo", "--out", tmp_path / "gone" / "x", "--n", "4", "--edges", "4"), "gone")


# --- arrays ----------------------------------------------------------------------------


def _xyz() -> np.ndarray:
  return np.random.default_rng(0).uniform(0.0, 8.0, size=(10, 3))


def _matrix(n: int = 10) -> np.ndarray:
  return 1.0 - np.eye(n)


def _with(array: np.ndarray, value: float) -> np.ndarray:
  out = array.copy()
  out[1, 2] = value
  return out


@pytest.mark.parametrize(
  "matrix",
  [_matrix()[:, :4], _matrix(4), _matrix(30), _matrix()[0], _with(_matrix(), np.nan),
   _with(_matrix(), np.inf)],
)
def test_a_weight_matrix_that_is_not_finite_and_n_by_n_is_refused(matrix: np.ndarray) -> None:
  x = _xyz()
  with pytest.raises(ValueError, match="weight_matrix"):
    run_pairwise_psa(x, x, weight_matrix=matrix)
  with pytest.raises(ValueError, match="weight_matrix"):
    run_pairwise_psa_batched_shared_graph(x[None], x[None], weight_matrix=matrix)


@pytest.mark.parametrize("matrix", [_matrix()[:, :4], _with(_matrix(), np.nan)])
def test_the_edge_builder_refuses_it_too(matrix: np.ndarray) -> None:
  with pytest.raises(ValueError, match="weight_matrix"):
    edges_from_dense_weight_matrix(matrix)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("which", [0, 1])
def test_coordinates_that_are_not_finite_cannot_build_weights(value: float, which: int) -> None:
  pair = [_xyz(), _xyz()]
  pair[which] = _with(pair[which], value)
  for method in ("intersect", "union", "linear", "minimal"):
    with pytest.raises(ValueError, match="finite"):
      run_pairwise_psa(*pair, weights=method)


@pytest.mark.parametrize("weights", [np.ones(4), np.full(10, np.nan), -np.ones(10), np.zeros(10)])
def test_alignment_weights_must_fit_the_sites(weights: np.ndarray) -> None:
  x = _xyz()
  with pytest.raises(ValueError, match="align_weights"):
    run_pairwise_psa(x, x, align_kabsch=True, align_weights=weights)
  with pytest.raises(ValueError, match="align_weights"):
    run_pairwise_psa_batched_shared_graph(x[None], x[None], weight_matrix=_matrix(), align_kabsch=True, align_weights=weights)


@pytest.mark.parametrize(("r_inner", "r_outer"), [(8.0, 6.0), (6.0, 6.0), (np.nan, 8.0), (6.0, np.nan)])
def test_linear_radii_must_be_in_order(r_inner: float, r_outer: float) -> None:
  x = _xyz()
  with pytest.raises(ValueError, match="r_inner"):
    run_pairwise_psa(x, x, weights="linear", r_inner=r_inner, r_outer=r_outer)
  with pytest.raises(ValueError, match="r_inner"):
    linear_decay_weights(x, r_inner, r_outer)


def test_equal_linear_radii_have_no_value_at_the_radius() -> None:
  """(d - r) / (r - r) is 0 / 0 at d == r, so no step function comes out of the formula."""
  with np.errstate(invalid="ignore"):
    assert np.isnan((np.float64(6.0) - 6.0) / (np.float64(6.0) - 6.0))


def test_an_empty_weights_name_is_refused() -> None:
  x = _xyz()
  with pytest.raises(ValueError, match="weights"):
    run_pairwise_psa(x, x, weights="")


@pytest.mark.parametrize("name", ["m.pdb1", "m"])
def test_models_are_counted_in_files_with_other_names(tmp_path: Path, name: str) -> None:
  pytest.importorskip("proxide")
  from psax.io.sites import load_sites

  path = write_models(tmp_path / name, [chain_text(backbone_xyz(_RES)), chain_text(backbone_xyz(_RES) + 5.0)])
  assert_close(load_sites(path, model=1).coords, load_sites(path, model=0).coords + 5.0, atol=2e-3)
  with pytest.raises(ValueError, match="has 2 models"):
    load_sites(path, model=2)


# --- values that are not there or are put somewhere else --------------------------------


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_the_writer_refuses_values_that_are_not_finite(tmp_path: Path, value: float) -> None:
  out = tmp_path / "o.pdb"
  with pytest.raises(ValueError, match="finite"):
    write_pdb_bfactors_per_residue(_template(tmp_path), out, [1.0, value], atom_name="CA")
  assert not out.exists()


@pytest.mark.parametrize("flag", [["--x64"], []])
def test_run_writes_the_rest_and_names_the_sites_without_a_value(tmp_path: Path, flag: list) -> None:
  pytest.importorskip("proxide")
  pytest.importorskip("Bio")
  text = chain_text(backbone_xyz(_RES)) + chain_text(backbone_xyz(1, shift=(500.0, 0.0, 0.0)), chain="B")
  path = _template(tmp_path, content=text.encode())
  npz, pdb = tmp_path / "o.npz", tmp_path / "o.pdb"
  result = _cli(
    "run", path, path, "--out", npz, "--bfactors-out", pdb, "--template-pdb", path, "--residues", "any_with_ca", *flag
  )
  assert result.exit_code == 1, result.output
  assert isinstance(result.exception, SystemExit), repr(result.exception)
  assert "B 1" in result.output
  assert "rank-deficient" in result.output.splitlines()[-1]
  assert npz.exists()
  assert not pdb.exists()


@pytest.mark.parametrize(("values", "field"), [("1,,3", "2"), ("1,2,", "3"), (",2", "1"), ("1, ,3", "2")])
def test_export_refuses_an_empty_field(tmp_path: Path, values: str, field: str) -> None:
  out = tmp_path / "o.pdb"
  _refused(_cli("export", _template(tmp_path), out, "--values", values), f"field {field}", "empty")
  assert not out.exists()


def test_export_refuses_a_blank_line_between_values(tmp_path: Path) -> None:
  values = tmp_path / "v.txt"
  values.write_text("1\n\n3\n")
  out = tmp_path / "o.pdb"
  _refused(_cli("export", _template(tmp_path), out, "--values-file", values), "line 2", "empty")
  assert not out.exists()


def test_export_accepts_blank_lines_after_the_values(tmp_path: Path) -> None:
  values = tmp_path / "v.txt"
  values.write_text("1\n2\n\n\n")
  result = _cli("export", _template(tmp_path), tmp_path / "o.pdb", "--values-file", values)
  assert result.exit_code == 0, result.output


def test_a_record_without_the_columns_does_not_shift_the_values(tmp_path: Path) -> None:
  lines = chain_text(backbone_xyz(_RES)).splitlines()
  lines[1] = lines[1][:54]  # the first CA record
  out = tmp_path / "o.pdb"
  with pytest.raises(ValueError, match="line 2"):
    write_pdb_bfactors_per_residue(
      _template(tmp_path, content="\n".join(lines).encode()), out, [1.0, 2.0], atom_name="CA"
    )
  assert not out.exists()


@pytest.mark.parametrize(("values", "warned"), [("2806.59,12345.6", True), ("2806.5,12345,1.25", False)])
def test_export_says_once_when_decimals_are_dropped(tmp_path: Path, values: str, warned: bool) -> None:
  result = _cli("export", _template(tmp_path), tmp_path / "o.pdb", "--values", values)
  assert result.exit_code == 0, result.output
  lines = [line for line in result.output.splitlines() if "decimals" in line]
  assert len(lines) == int(warned), result.output


def test_a_negative_weight_is_refused() -> None:
  x = _xyz()
  matrix = _with(_matrix(), -1.0)
  with pytest.raises(ValueError, match="negative"):
    run_pairwise_psa(x, x, weight_matrix=matrix)
  with pytest.raises(ValueError, match="negative"):
    run_pairwise_psa_batched_shared_graph(x[None], x[None], weight_matrix=matrix)
  with pytest.raises(ValueError, match="negative"):
    edges_from_dense_weight_matrix(matrix)


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_emit_stablehlo_refuses_a_ridge_that_is_not_finite(tmp_path: Path, value: str) -> None:
  out = tmp_path / "x"
  _refused(_cli("emit-stablehlo", "--out", out, "--n", "4", "--edges", "4", "--ridge-eps", value), "ridge")
  assert not out.exists()
