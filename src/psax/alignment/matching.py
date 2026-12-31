"""Match the sites of two structures by sequence, chain by chain. Runs on the host.

The procedure is that of ``psa/sequence.py`` in Sartori-Lab/PSA (MIT licence, commit
``a55f44e``): the reference file gives the sequence of each chain, the other file's chain is
aligned to it globally (match 1, mismatch 0, gap opening -0.5, gap extension -0.1), the
first of the best alignments is taken, and aligned residues that give sites in both files are
matched. The alignment itself is Biopython's ``PairwiseAligner``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from psax.diagnostics import PSAWarning
from psax.io.sites import SiteTable


@dataclass(frozen=True)
class Matching:
  """``ref_index[k]`` of the reference table and ``def_index[k]`` of the other are one site."""

  ref_index: np.ndarray
  def_index: np.ndarray
  chain_pairs: tuple[tuple[str, str], ...]
  """``(reference chain, deformed chain)`` for every pair that was aligned."""
  unmatched_ref_chains: tuple[str, ...]
  unmatched_def_chains: tuple[str, ...]


def _chain_pairs(
  ref_chains: list[str], def_chains: list[str], chain_map: Mapping[str, str]
) -> list[tuple[str, str]]:
  """Which chains are aligned: the mapped ones, then equal names among those left."""
  targets = list(chain_map.values())
  unknown = sorted(set(chain_map) - set(ref_chains)) + sorted(set(targets) - set(def_chains))
  if unknown:
    msg = (
      f"chain_map names chains that have no residues: {', '.join(map(repr, unknown))} "
      f"(reference chains {ref_chains}, deformed chains {def_chains}; keys are reference names)"
    )
    raise ValueError(msg)
  if len(set(targets)) != len(targets):
    msg = f"chain_map sends two reference chains to the same deformed chain: {dict(chain_map)}"
    raise ValueError(msg)
  pairs = []
  for name in ref_chains:
    if name in chain_map:
      pairs.append((name, chain_map[name]))
    elif name in def_chains and name not in targets:
      pairs.append((name, name))
  return pairs


def check_chain_map(ref: SiteTable, deformed: SiteTable, chain_map: Mapping[str, str]) -> None:
  """Raise ``ValueError`` if ``chain_map`` names an absent chain or uses a target twice."""
  _chain_pairs(
    list(dict.fromkeys(ref.res_chain.tolist())),
    list(dict.fromkeys(deformed.res_chain.tolist())),
    chain_map,
  )


def _isolated(at_ref: np.ndarray, at_def: np.ndarray) -> np.ndarray:
  """Aligned pairs in a run of one or two that a gap separates from the rest of the alignment."""
  starts = np.concatenate([[True], (np.diff(at_ref) != 1) | (np.diff(at_def) != 1)])
  run = np.cumsum(starts) - 1
  if at_ref.size == 0 or run[-1] == 0:
    return np.zeros(at_ref.size, dtype=bool)
  return np.bincount(run)[run] <= 2


def _doubts(
  ref: SiteTable,
  deformed: SiteTable,
  chain_pair: tuple[str, str],
  ref_residues: np.ndarray,
  def_residues: np.ndarray,
  matched: np.ndarray,
) -> list[str]:
  """What looks wrong about one aligned chain pair; ``matched`` marks the pairs that give sites.

  Two rules. A matched pair is reported when it lies in a run of at most two aligned
  residues, consecutive in both sequences, with a gap between that run and the rest (a
  truncated chain can end with its last residue paired far away). The chain pair is reported
  when fewer than half of its matched residues share the commonest difference between the two
  residue numbers (a constant renumbering has one difference everywhere and is not reported).
  """
  name = f"chain {chain_pair[0]}" if chain_pair[0] == chain_pair[1] else f"chains {chain_pair[0]}/{chain_pair[1]}"
  found = []
  far = np.flatnonzero(_isolated(ref_residues, def_residues) & matched)
  if far.size:
    shown = [
      f"{ref.res_chain[a]}:{ref.res_resname[a]}{ref.res_number[a]}{ref.res_icode[a]} with "
      f"{deformed.res_chain[b]}:{deformed.res_resname[b]}{deformed.res_number[b]}{deformed.res_icode[b]}"
      for a, b in zip(ref_residues[far[:3]], def_residues[far[:3]])
    ]
    found.append(f"{name}: {far.size} matched pair(s) stand apart from the alignment ({'; '.join(shown)})")
  offsets = deformed.res_number[def_residues[matched]] - ref.res_number[ref_residues[matched]]
  if offsets.size:
    common = np.unique(offsets, return_counts=True)[1].max()
    if 2 * common < offsets.size:
      found.append(
        f"{name}: only {common} of {offsets.size} matched residues share one offset between the two numberings"
      )
  return found


def _aligned_residues(ref_sequence: str, def_sequence: str) -> tuple[np.ndarray, np.ndarray]:
  """Positions paired by the first of the best global alignments."""
  try:
    from Bio import Align
  except ImportError as exc:
    msg = (
      "Matching residues by sequence needs Biopython: pip install 'psax[match]'. "
      "For two files with identical residue lists, use pairing='position'."
    )
    raise ImportError(msg) from exc

  aligner = Align.PairwiseAligner()
  aligner.mode = "global"
  aligner.match_score = 1.0
  aligner.mismatch_score = 0.0
  aligner.open_gap_score = -0.5
  aligner.extend_gap_score = -0.1
  blocks = np.asarray(aligner.align(ref_sequence, def_sequence)[0].aligned, dtype=np.int64)
  blocks = blocks.reshape(2, -1, 2)
  return tuple(
    np.concatenate([np.arange(start, stop) for start, stop in side] or [np.empty(0, np.int64)])
    for side in blocks
  )


def match_sites(
  ref: SiteTable,
  deformed: SiteTable,
  *,
  chain_map: Mapping[str, str] | None = None,
) -> Matching:
  """Match sites of ``deformed`` to sites of ``ref``.

  Args:
    ref: Site table of the reference file; its chains give the reference sequences.
    deformed: Site table of the other file.
    chain_map: ``{reference chain name: deformed chain name}``. Chains not named pair with
      the chain of the same name, unless the map already uses it. The mapping is read, never
      changed.

  Returns:
    :class:`Matching`, in the order of the reference sites. Sites are matched when their
    residues are aligned (equal or not) and they have the same atom name. PSA instead pairs
    the two selected atom lists by position, which can shift if the lists differ.

  A :class:`~psax.diagnostics.PSAWarning` is raised, and the matching kept, when a matched
  pair stands apart from the rest of the alignment or the numbering of most matched residues
  has no common offset (the rules are in ``_doubts``).

  Raises:
    ImportError: without Biopython.
    ValueError: for an unusable ``chain_map``, or if no site matches.
  """
  ref_chains = list(dict.fromkeys(ref.res_chain.tolist()))
  def_chains = list(dict.fromkeys(deformed.res_chain.tolist()))
  pairs = _chain_pairs(ref_chains, def_chains, dict(chain_map or {}))

  def_residue_of = np.full(len(ref.res_chain), -1, dtype=np.int64)
  aligned = []
  for ref_name, def_name in pairs:
    ref_rows = np.flatnonzero(ref.res_chain == ref_name)
    def_rows = np.flatnonzero(deformed.res_chain == def_name)
    at_ref, at_def = _aligned_residues("".join(ref.res_letter[ref_rows]), "".join(deformed.res_letter[def_rows]))
    def_residue_of[ref_rows[at_ref]] = def_rows[at_def]
    aligned.append(((ref_name, def_name), ref_rows[at_ref], def_rows[at_def]))

  names = np.unique(np.concatenate([ref.atom_name, deformed.atom_name]))
  def_key = deformed.residue * len(names) + np.searchsorted(names, deformed.atom_name)
  partner = def_residue_of[ref.residue]
  ref_key = np.where(partner >= 0, partner * len(names) + np.searchsorted(names, ref.atom_name), -1)
  _, ref_index, def_index = np.intersect1d(ref_key, def_key, return_indices=True)
  order = np.argsort(ref_index)
  if order.size == 0:
    msg = f"no site matches between the two files (chains aligned: {pairs or 'none'})"
    raise ValueError(msg)
  with_site = np.zeros(len(ref.res_chain), dtype=bool)
  with_site[ref.residue[ref_index]] = True
  doubts = [
    doubt
    for chain_pair, ref_residues, def_residues in aligned
    for doubt in _doubts(ref, deformed, chain_pair, ref_residues, def_residues, with_site[ref_residues])
  ]
  if doubts:
    warnings.warn(
      "check this matching, the sites are paired as aligned: " + "; ".join(doubts),
      PSAWarning,
      stacklevel=2,
    )
  return Matching(
    ref_index=ref_index[order],
    def_index=def_index[order],
    chain_pairs=tuple(pairs),
    unmatched_ref_chains=tuple(c for c in ref_chains if c not in {a for a, _ in pairs}),
    unmatched_def_chains=tuple(c for c in def_chains if c not in {b for _, b in pairs}),
  )
