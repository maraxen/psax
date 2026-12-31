"""One site table per structure file.

The rules for what counts follow Sartori-Lab/PSA (MIT licence, commit ``a55f44e``;
``psa/load.py``, with the peptide definition of Biopython's ``PPBuilder`` that it calls).
They are applied here to the atom records that proxide reads. Parsing runs on the host.

One thing is not copied: where the records of two residue names at one position are
interleaved atom by atom, Biopython's PDB parser drops most of their atoms. Here all are read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

from psax.io.models import require_readable, single_model_file

Selection = Literal["CA", "CAB", "backbone", "backbone_mean", "all"]
ResidueRule = Literal["psa", "any_with_ca"]
AltlocRule = Literal["psa", "highest_occupancy"]

_SELECTED_NAMES = {
  "CA": ("CA",),
  "CAB": ("CA", "CB"),
  "backbone": ("N", "CA", "C", "O"),
  "backbone_mean": ("N", "CA", "C", "O"),
  "all": None,
}
_STANDARD = dict(
  zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
  )
)
_OTHER_LETTERS = {"MSE": "M", "SEC": "U", "PYL": "O"}
_WATER = frozenset({"HOH", "WAT"})
_PEPTIDE_BOND_A = 1.8


class AtomRecords(NamedTuple):
  """Every atom record of one model, in file order, with all alternate locations."""

  chain: list[str]
  number: list[int]
  icode: list[str]
  res_name: list[str]
  atom_name: list[str]
  altloc: list[str]
  element: list[str]
  occupancy: np.ndarray
  hetero: list[bool]
  coords: np.ndarray


@dataclass(frozen=True)
class SiteTable:
  """Sites of one structure, with the residues they belong to.

  The ``res_*`` arrays list, chain by chain (sorted by chain name) and in file order, the
  residues that make up each chain's sequence, including those that give no site
  (``res_reason`` says why). The other arrays have one entry per site.
  """

  chain: np.ndarray
  number: np.ndarray
  icode: np.ndarray
  res_name: np.ndarray
  atom_name: np.ndarray
  altloc: np.ndarray
  element: np.ndarray
  coords: np.ndarray
  residue: np.ndarray
  res_chain: np.ndarray
  res_number: np.ndarray
  res_icode: np.ndarray
  res_resname: np.ndarray
  res_letter: np.ndarray
  res_reason: np.ndarray
  dropped: tuple[tuple[str, int, str, str, str], ...]
  """``(chain, number, insertion code, residue name, reason)`` for every residue left out,
  water excepted."""

  def __len__(self) -> int:
    return len(self.number)


def read_atoms(path: str | Path, model: int = 0) -> AtomRecords:
  """Read one model (counted from 0) of a PDB or mmCIF file with proxide.

  mmCIF files are read with the author's chain names and residue numbers.
  """
  try:
    from proxide.io.parsing.backend import parse_mmcif_rust, parse_pdb_raw_rust
  except ImportError as exc:
    msg = "proxide is required to read structure files; pip install /path/to/proxide"
    raise ImportError(msg) from exc

  require_readable(path)
  if Path(path).suffix.lower() in (".cif", ".mmcif"):
    raw = parse_mmcif_rust(path, altloc="all")
    ids = np.asarray(raw.model_ids)
    models = list(dict.fromkeys(ids.tolist()))
    if not 0 <= model < len(models):
      msg = f"{path} has {len(models)} models; model {model} does not exist"
      raise ValueError(msg)
    rows = np.flatnonzero(ids == models[model])
  else:
    with single_model_file(path, model) as (model_path, model_in_file):
      if model_in_file:
        msg = f"{path} has one model; model {model} does not exist"
        raise ValueError(msg)
      raw = parse_pdb_raw_rust(model_path, altloc="all")
    rows = np.arange(raw.num_atoms)

  def pick(values) -> list[str]:
    return [str(values[i]).strip() for i in rows]

  altloc = ["" if a in (".", "?") else a for a in pick(raw.alt_locs)]
  return AtomRecords(
    chain=pick(raw.chain_ids),
    number=[int(raw.res_ids[i]) for i in rows],
    icode=["" if c in (".", "?") else c for c in pick(raw.insertion_codes)],
    res_name=pick(raw.res_names),
    atom_name=pick(raw.atom_names),
    altloc=altloc,
    element=pick(raw.elements),
    occupancy=np.asarray(raw.occupancies, dtype=np.float32)[rows],
    hetero=[bool(raw.is_hetatm[i]) for i in rows],
    coords=np.asarray(raw.coords, dtype=np.float32).reshape(-1, 3)[rows],
  )


class _Residue:
  """A residue while its records are being collected."""

  def __init__(self, chain: str, number: int, icode: str) -> None:
    self.chain, self.number, self.icode = chain, number, icode
    self.res_name = ""
    self.rows: list[int] = []
    self.names: set[str] = set()
    self.atoms: dict[str, list[int]] = {}
    self.selected: dict[str, int] = {}

  def collect(self, records: AtomRecords, residues: ResidueRule, altloc: AltlocRule) -> None:
    """Group the atom records by name and pick the record that stands for each atom."""
    if len(self.names) > 1 and altloc == "highest_occupancy":
      best = max(self.rows, key=lambda i: records.occupancy[i])
      self.res_name = records.res_name[best]
    for i in self.rows:
      if records.res_name[i] == self.res_name:
        self.atoms.setdefault(records.atom_name[i], []).append(i)
    for name, rows in self.atoms.items():
      self.selected[name] = max(rows, key=lambda i: records.occupancy[i]) if self.is_disordered(records, name) else rows[0]

  def is_disordered(self, records: AtomRecords, name: str) -> bool:
    return any(records.altloc[i] for i in self.atoms[name])


def _group(records: AtomRecords) -> dict[str, list[_Residue]]:
  """Residues of each chain in order of first appearance."""
  chains: dict[str, dict[tuple, _Residue]] = {}
  for i, chain in enumerate(records.chain):
    name = records.res_name[i]
    kind = "" if not records.hetero[i] else ("W" if name in _WATER else f"H_{name}")
    key = (kind, records.number[i], records.icode[i])
    group = chains.setdefault(chain, {})
    residue = group.get(key)
    if residue is None:
      residue = group[key] = _Residue(chain, records.number[i], records.icode[i])
    residue.rows.append(i)
    residue.names.add(name)
    residue.res_name = name
  return {chain: list(group.values()) for chain, group in chains.items()}


def _bonded(records: AtomRecords, first: _Residue, second: _Residue) -> bool:
  """Peptide bond from ``first`` to ``second``; selects the bonded alternate locations."""
  if "C" not in first.atoms or "N" not in second.atoms:
    return False
  carbons = sorted(first.atoms["C"], key=lambda i: records.altloc[i])
  nitrogens = sorted(second.atoms["N"], key=lambda i: records.altloc[i])
  for n in nitrogens:
    for c in carbons:
      a, b = records.altloc[n], records.altloc[c]
      if a != b and a and b:
        continue
      step = records.coords[c] - records.coords[n]
      if np.sqrt(np.dot(step, step)) < _PEPTIDE_BOND_A:
        first.selected["C"] = c
        second.selected["N"] = n
        return True
  return False


def _peptide_members(records: AtomRecords, residues: list[_Residue]) -> np.ndarray:
  """Which residues belong to a run of two or more bonded standard amino acids."""
  member = np.zeros(len(residues), dtype=bool)
  for i in range(len(residues) - 1):
    first, second = residues[i], residues[i + 1]
    if first.res_name in _STANDARD and second.res_name in _STANDARD and _bonded(records, first, second):
      member[i] = member[i + 1] = True
  return member


def _reason(records: AtomRecords, residue: _Residue, residues: ResidueRule, altloc: AltlocRule) -> str:
  """Why a residue of the sequence gives no site, or an empty string."""
  if altloc == "psa" and len(residue.names) > 1:
    return "more than one residue name at this position"
  if "CA" not in residue.atoms:
    return "no CA atom"
  if altloc == "psa" and residue.is_disordered(records, "CA"):
    return "CA has alternate locations"
  return ""


def load_sites(
  path: str | Path,
  *,
  selection: Selection = "CA",
  chains: list[str] | None = None,
  model: int = 0,
  residues: ResidueRule = "psa",
  altloc: AltlocRule = "psa",
) -> SiteTable:
  """Build the site table of one file.

  Args:
    path: PDB or mmCIF file.
    selection: Which atoms are sites. ``"CA"``, ``"CAB"`` (CA and CB), ``"backbone"``
      (N, CA, C and O, each a site), ``"all"``, or ``"backbone_mean"`` (one site per residue,
      the mean of N, CA, C and O; residues lacking any of the four are left out).
    chains: Chain names to keep; all if None.
    model: Position of the model in the file, counted from 0.
    residues: ``"psa"`` (default) keeps standard amino acids that are peptide-bonded to a
      neighbour (C-N below 1.8 A) and have a CA, as PSA does; modified residues such as MSE
      are left out and end a peptide. ``"any_with_ca"`` keeps every residue that has a CA
      carbon.
    altloc: ``"psa"`` (default) drops a residue whose CA has alternate locations, leaves
      other atoms with alternate locations out of every selection except ``"all"`` (where the
      highest occupancy, or the peptide-bonded one for N and C, is used), and drops positions
      with two residue names. ``"highest_occupancy"`` keeps all of these, using the highest
      occupancy.

  Returns:
    :class:`SiteTable`, chains sorted by name, residues in file order.

  Raises:
    ValueError: for an unknown setting, a chain that is not in the file, a model that does
      not exist, or a file that yields no site.
  """
  if selection not in _SELECTED_NAMES:
    msg = f"selection must be one of {sorted(_SELECTED_NAMES)}, got {selection!r}"
    raise ValueError(msg)
  if residues not in ("psa", "any_with_ca"):
    msg = f"residues must be 'psa' or 'any_with_ca', got {residues!r}"
    raise ValueError(msg)
  if altloc not in ("psa", "highest_occupancy"):
    msg = f"altloc must be 'psa' or 'highest_occupancy', got {altloc!r}"
    raise ValueError(msg)

  records = read_atoms(path, model)
  grouped = _group(records)
  if chains is not None:
    absent = sorted(set(chains) - set(grouped))
    if absent:
      msg = f"{path} has no chain {', '.join(map(repr, absent))}; chains are {sorted(grouped)}"
      raise ValueError(msg)

  wanted = _SELECTED_NAMES[selection]
  dropped: list[tuple[str, int, str, str, str]] = []
  sequence: list[tuple[_Residue, str]] = []
  sites: list[tuple[int, str, str, str, np.ndarray]] = []
  for chain in sorted(grouped):
    if chains is not None and chain not in chains:
      continue
    group = grouped[chain]
    for residue in group:
      residue.collect(records, residues, altloc)
    if residues == "psa":
      member = _peptide_members(records, group)
    else:
      member = np.array([
        "CA" in r.atoms and records.element[r.selected["CA"]].upper() == "C" for r in group
      ])
    for residue, in_sequence in zip(group, member):
      label = (chain, residue.number, residue.icode, residue.res_name)
      if not in_sequence:
        if residue.res_name in _WATER:  # solvent is not a residue that was left out
          continue
        if residues == "any_with_ca":
          why = "no CA carbon"
        elif residue.res_name not in _STANDARD:
          why = "not a standard amino acid"
        else:
          why = "not peptide-bonded to a neighbour"
        dropped.append((*label, why))
        continue
      why = _reason(records, residue, residues, altloc)
      names = []
      if not why:
        names = [
          name
          for name in residue.atoms
          if (wanted is None or name in wanted)
          and not (altloc == "psa" and wanted is not None and residue.is_disordered(records, name))
        ]
        if selection == "backbone_mean":
          if len(names) == len(wanted):
            rows = [residue.selected[n] for n in wanted]
            sites.append((len(sequence), "BB", "", "", records.coords[rows].mean(axis=0)))
          else:
            why = "lacks one of N, CA, C, O"
        else:
          for name in names:
            row = residue.selected[name]
            sites.append(
              (len(sequence), name, records.altloc[row], records.element[row], records.coords[row])
            )
      if why:
        dropped.append((*label, why))
      sequence.append((residue, why))

  if not sites:
    msg = (
      f"{path} gives no site for selection {selection!r} with residues={residues!r}. "
      "residues='psa' needs standard amino acids that are peptide-bonded (N, CA and C "
      "present), so a CA-only model needs residues='any_with_ca'."
    )
    raise ValueError(msg)

  def strings(values) -> np.ndarray:
    return np.array(list(values), dtype=str)

  res_chain = strings(r.chain for r, _ in sequence)
  res_number = np.array([r.number for r, _ in sequence], dtype=np.int64)
  res_icode = strings(r.icode for r, _ in sequence)
  res_resname = strings(r.res_name for r, _ in sequence)
  residue = np.array([s[0] for s in sites], dtype=np.int64)
  return SiteTable(
    chain=res_chain[residue],
    number=res_number[residue],
    icode=res_icode[residue],
    res_name=res_resname[residue],
    atom_name=strings(s[1] for s in sites),
    altloc=strings(s[2] for s in sites),
    element=strings(s[3] for s in sites),
    coords=np.stack([s[4] for s in sites]),
    residue=residue,
    res_chain=res_chain,
    res_number=res_number,
    res_icode=res_icode,
    res_resname=res_resname,
    res_letter=strings(_STANDARD.get(r.res_name, _OTHER_LETTERS.get(r.res_name, "X")) for r, _ in sequence),
    res_reason=strings(why for _, why in sequence),
    dropped=tuple(dropped),
  )
