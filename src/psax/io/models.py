"""Choose one model of a structure file."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_PDB_SUFFIXES = (".pdb", ".ent", ".brk")


def require_readable(path: str | Path) -> None:
  """Refuse, by name, a structure file that is absent or compressed.

  Raises:
    FileNotFoundError: if ``path`` is not a file.
    ValueError: for a ``.gz`` file.
  """
  if not Path(path).is_file():
    msg = f"no such file: {path}"
    raise FileNotFoundError(msg)
  if Path(path).suffix.lower() == ".gz":
    msg = f"{path} is compressed, and compressed structure files are not read; decompress it first"
    raise ValueError(msg)


@contextmanager
def single_model_file(path: str | Path, model: int = 0) -> Iterator[tuple[str, int]]:
  """Yield ``(path to parse, model position in that path)`` for ``model`` (counted from 0).

  A PDB file with MODEL records is cut down to the records of the requested model, so that
  models of different sizes can be read. Any other file is yielded unchanged.

  Raises:
    ValueError: if ``model`` is negative or the PDB file has no such model, or the file is
      compressed.
    FileNotFoundError: if there is no such file.
  """
  require_readable(path)
  path = Path(path)
  if model < 0:
    msg = f"model must be 0 or larger, got {model}"
    raise ValueError(msg)
  suffix = path.suffix.lower()
  # ``.pdb1`` and friends, and a name without a suffix, are read as PDB too.
  if suffix and suffix not in _PDB_SUFFIXES and not re.fullmatch(r"\.pdb\d+", suffix):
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
    cut = Path(folder) / "model.pdb"
    cut.write_text("".join(blocks[model]))
    yield str(cut), 0
