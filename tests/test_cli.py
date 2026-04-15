"""Typer CLI smoke tests."""

import pytest
import typer.testing

from psax.cli.main import app

pytestmark = pytest.mark.unit


def test_version_command() -> None:
  runner = typer.testing.CliRunner()
  result = runner.invoke(app, ["version"])
  assert result.exit_code == 0
  assert result.stdout.strip()


def test_export_command(tmp_path) -> None:
  pdb = (
    "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C\n"
  )
  inp = tmp_path / "in.pdb"
  out = tmp_path / "out.pdb"
  inp.write_text(pdb)
  runner = typer.testing.CliRunner()
  result = runner.invoke(app, ["export", str(inp), str(out), "--values", "1.5"])
  assert result.exit_code == 0
  assert "1.50" in out.read_text() or " 1.50" in out.read_text()
