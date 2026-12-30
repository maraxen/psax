"""Small constructed structure files for loader, matching and pipeline tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

BACKBONE = ("N", "CA", "C", "O")


def atom_line(
  serial: int,
  name: str,
  res_name: str,
  chain: str,
  number: int,
  xyz,
  *,
  icode: str = " ",
  altloc: str = " ",
  occupancy: float = 1.0,
  record: str = "ATOM",
) -> str:
  """One fixed-column PDB coordinate record."""
  field = name if len(name) == 4 else f" {name:<3}"
  return (
    f"{record:<6}{serial:>5} {field}{altloc}{res_name:>3} {chain}{number:>4}{icode}   "
    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occupancy:6.2f}{0.0:6.2f}          {name[0]:>2}\n"
  )


def backbone_xyz(n_residues: int, *, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
  """``(n_residues, 4, 3)`` N, CA, C, O positions with C(i)-N(i+1) distances of 1.33 A."""
  out = np.zeros((n_residues, 4, 3))
  for r in range(n_residues):
    for a in range(4):
      t = r * 3 + a
      angle = np.radians(t * 100.0 / 3.0)
      out[r, a] = (2.0 * np.cos(angle), 2.0 * np.sin(angle), 0.5 * t)
    out[r, 3] = out[r, 2] + (1.2, 0.0, 0.0)
    if r:
      out[r] += out[r - 1, 2] + (0.0, 0.0, 1.33) - out[r, 0]
  return out + np.asarray(shift, dtype=float)


def chain_text(
  xyz: np.ndarray,
  *,
  chain: str = "A",
  res_names: list[str] | None = None,
  numbers: list[int] | None = None,
  omit: set[tuple[int, str]] = frozenset(),
  first_serial: int = 1,
) -> str:
  """PDB records for one chain; ``omit`` holds ``(residue position, atom name)`` pairs."""
  n = xyz.shape[0]
  res_names = res_names or ["ALA"] * n
  numbers = numbers or list(range(1, n + 1))
  lines = []
  serial = first_serial
  for r in range(n):
    for a, name in enumerate(BACKBONE):
      if (r, name) not in omit:
        lines.append(atom_line(serial, name, res_names[r], chain, numbers[r], xyz[r, a]))
        serial += 1
  return "".join(lines)


def write_models(path: Path, models: list[str]) -> Path:
  """Write one PDB file with a MODEL block per entry."""
  path.write_text("".join(f"MODEL     {i + 1:>4}\n{text}ENDMDL\n" for i, text in enumerate(models)))
  return path


def mmcif_models(models: list[np.ndarray], *, chain: str = "bb", first_number: int = 11) -> str:
  """mmCIF text with one model per ``(n_residues, 4, 3)`` array, all alanine."""
  columns = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id "
    "pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_asym_id "
    "pdbx_PDB_model_num"
  ).split()
  text = "data_t\nloop_\n" + "".join(f"_atom_site.{c}\n" for c in columns)
  serial = 1
  for model, xyz in enumerate(models, start=1):
    for r in range(len(xyz)):
      for a, name in enumerate(BACKBONE):
        x, y, z = xyz[r, a]
        text += (
          f"ATOM {serial} {name[0]} {name} . ALA A {r + 1} ? {x:.3f} {y:.3f} {z:.3f} 1.0 0.0 "
          f"{r + first_number} {chain} {model}\n"
        )
        serial += 1
  return text + "#\n"


def rotation(axis, degrees: float) -> np.ndarray:
  """Rotation matrix about ``axis`` (Rodrigues)."""
  n = np.asarray(axis, dtype=float)
  n = n / np.linalg.norm(n)
  k = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
  t = np.radians(degrees)
  return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
