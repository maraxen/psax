"""Choose one model of a structure file."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_PDB_SUFFIXES = (".pdb", ".ent", ".brk")


@contextmanager
def single_model_file(path: str | Path, model: int = 0) -> Iterator[tuple[str, int]]:
  """Yield ``(path to parse, model position in that path)`` for ``model`` (counted from 0).

  A PDB file with MODEL records is cut down to the records of the requested model, so that
  models of different sizes can be read. Any other file is yielded unchanged.

  Raises:
    ValueError: if ``model`` is negative or the PDB file has no such model.
  """
  path = Path(path)
  if model < 0:
    msg = f"model must be 0 or larger, got {model}"
    raise ValueError(msg)
  if path.suffix.lower() not in _PDB_SUFFIXES:
    yield str(path), model
    return
  blocks: list[list[str]] = []
  current: list[str] | None = None
  with path.open() as handle:
    for line in handle:
      if line.startswith("MODEL"):
        current = []
        blocks.append(current)
      elif line.startswith("ENDMDL"):
        current = None
      elif current is not None:
        current.append(line)
  if not blocks:
    yield str(path), model
    return
  if model >= len(blocks):
    msg = f"{path} has {len(blocks)} models; model {model} does not exist"
    raise ValueError(msg)
  with tempfile.TemporaryDirectory() as folder:
    cut = Path(folder) / f"model{path.suffix}"
    cut.write_text("".join(blocks[model]))
    yield str(cut), 0
