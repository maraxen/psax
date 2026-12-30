"""PSA pipeline: two files or coordinate sets → weights → edges → per-site quantities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from psax.alignment.matching import match_sites
from psax.alignment.structure import apply_rigid, kabsch_rotation_translation
from psax.core.deformation import deformation_gradient_per_site
from psax.core.energy import saint_venant_kirchhoff_energy_density
from psax.core.strain import (
  green_lagrange_strain,
  principal_strain_eigenvalues,
  rotation_axis_angle_from_deformation_gradient,
)
from psax.batch.pairwise import deformation_gradient_per_site_vmap_pairs
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.io.sites import AltlocRule, ResidueRule, Selection, SiteTable, load_sites
from psax.weights.pairwise import (
  intersect_binary_weights,
  linear_weights_two_structure_average,
  minimal_knn_weights,
  union_binary_weights,
)

WeightMethod = Literal["linear", "intersect", "union", "minimal"]
_LABEL_FIELDS = ("chain", "number", "icode", "res_name", "atom_name", "altloc")


class SiteLabels(NamedTuple):
  """What each row of a result is, in one of the two files."""

  chain: np.ndarray
  number: np.ndarray
  icode: np.ndarray
  res_name: np.ndarray
  atom_name: np.ndarray
  altloc: np.ndarray


@partial(jax.jit, static_argnames=("axis_convention",))
def strain_readouts(
  deformation_gradient: jnp.ndarray,
  *,
  axis_convention: str = "right_handed",
) -> dict[str, jnp.ndarray]:
  """Every per-site quantity derived from F, for any leading shape ``(..., 3, 3)``.

  ``squared_stretches`` are the eigenvalues of ``2 E + I`` in ascending order;
  ``rotation_angle`` is in radians; ``energy_density`` is the Saint Venant-Kirchhoff density
  (J/m^3) with the default Lame parameters.
  """
  strain = green_lagrange_strain(deformation_gradient)
  eigenvalues = principal_strain_eigenvalues(strain)
  axis, angle = rotation_axis_angle_from_deformation_gradient(
    deformation_gradient, axis_convention=axis_convention
  )
  return {
    "green_lagrange_strain": strain,
    "principal_strain_eigenvalues": eigenvalues,
    "squared_stretches": 2.0 * eigenvalues + 1.0,
    "rotation_angle": angle,
    "rotation_axis": axis,
    "energy_density": saint_venant_kirchhoff_energy_density(strain),
  }


_ARRAY_FIELDS = (
  "x_ref",
  "x_def",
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


@dataclass(frozen=True)
class PairwisePSABatchResult:
  """Outputs for ``B`` aligned pairs, shapes leading with ``(B, N, …)``; edges are shared."""

  x_ref: jnp.ndarray
  x_def: jnp.ndarray
  deformation_gradient: jnp.ndarray
  green_lagrange_strain: jnp.ndarray
  principal_strain_eigenvalues: jnp.ndarray
  squared_stretches: jnp.ndarray
  rotation_angle: jnp.ndarray
  rotation_axis: jnp.ndarray
  energy_density: jnp.ndarray
  edges_i: jnp.ndarray
  edges_j: jnp.ndarray
  edge_weights: jnp.ndarray

  def as_numpy_dict(self) -> dict[str, np.ndarray]:
    """Every array as ``numpy``, suitable for ``np.savez``."""
    return {name: np.asarray(getattr(self, name)) for name in _ARRAY_FIELDS}


@dataclass(frozen=True)
class PairwisePSAResult:
  """Outputs from one reference–deformed pair with a shared weight graph.

  Row ``i`` of every per-site array is the site ``ref_labels[i]`` / ``def_labels[i]``. The
  labels and the fields after them are filled only when the pair came from files.
  """

  x_ref: jnp.ndarray
  x_def: jnp.ndarray
  deformation_gradient: jnp.ndarray
  green_lagrange_strain: jnp.ndarray
  principal_strain_eigenvalues: jnp.ndarray
  squared_stretches: jnp.ndarray
  rotation_angle: jnp.ndarray
  rotation_axis: jnp.ndarray
  energy_density: jnp.ndarray
  edges_i: jnp.ndarray
  edges_j: jnp.ndarray
  edge_weights: jnp.ndarray
  ref_labels: SiteLabels | None = None
  def_labels: SiteLabels | None = None
  chain_pairs: tuple[tuple[str, str], ...] = ()
  unmatched_ref_chains: tuple[str, ...] = ()
  unmatched_def_chains: tuple[str, ...] = ()
  ref_dropped: tuple[tuple[str, int, str, str, str], ...] = ()
  def_dropped: tuple[tuple[str, int, str, str, str], ...] = ()

  def as_numpy_dict(self) -> dict[str, np.ndarray]:
    """Every array and label as ``numpy``, suitable for ``np.savez`` (no pickled objects)."""
    out = {name: np.asarray(getattr(self, name)) for name in _ARRAY_FIELDS}
    for side, labels in (("ref", self.ref_labels), ("def", self.def_labels)):
      if labels is not None:
        out |= {f"{side}_{name}": np.asarray(value) for name, value in zip(labels._fields, labels)}
    return out


def _weights(
  x_ref: jnp.ndarray,
  x_def: jnp.ndarray,
  method: str,
  r_inner: float,
  r_outer: float,
  radius: float,
  neighbors: int,
) -> np.ndarray:
  if method == "linear":
    built = linear_weights_two_structure_average(x_ref, x_def, r_inner, r_outer)
  elif method == "intersect":
    built = intersect_binary_weights(x_ref, x_def, radius)
  elif method == "union":
    built = union_binary_weights(x_ref, x_def, radius)
  elif method == "minimal":
    built = minimal_knn_weights(np.asarray(x_ref), neighbors)
  else:
    msg = f"weights must be 'linear', 'intersect', 'union' or 'minimal', got {method!r}"
    raise ValueError(msg)
  return np.asarray(built, dtype=np.float64)


def run_pairwise_psa(
  x_ref: jnp.ndarray | np.ndarray,
  x_def: jnp.ndarray | np.ndarray,
  *,
  weight_matrix: np.ndarray | None = None,
  r_inner: float = 6.0,
  r_outer: float = 8.0,
  ridge_eps: float = 0.0,
  align_kabsch: bool = False,
  align_weights: jnp.ndarray | np.ndarray | None = None,
  weights: WeightMethod = "linear",
  radius: float = 6.0,
  neighbors: int = 3,
  axis_convention: str = "right_handed",
) -> PairwisePSAResult:
  """Compute per-site **F** and everything derived from it (see :func:`strain_readouts`).

  When ``align_kabsch`` is True, aligns ``x_def`` onto ``x_ref`` (weighted Kabsch)
  before PSA. Alignment uses uniform weights unless ``align_weights`` is given.

  Args:
      x_ref: Reference coordinates (N, 3).
      x_def: Deformed coordinates (N, 3), same length as ``x_ref``.
      weight_matrix: Optional dense (N, N) nonnegative weights (diagonal ignored); replaces
          ``weights`` and its parameters.
      r_inner, r_outer: Decay radii of ``weights="linear"`` (PSA: 6 and 8).
      ridge_eps: Tikhonov on each site's D matrix (passed to the solver).
      align_kabsch: If True, superpose deformed onto reference first.
      align_weights: Optional (N,) positive weights for Kabsch.
      weights: ``"linear"`` (default; average of the two structures), ``"intersect"``,
          ``"union"`` (0/1 weights within ``radius``; PSA's own default method is
          intersect at 6, and its README uses 10) or ``"minimal"`` (``neighbors`` nearest
          in the reference).
      radius: Cutoff of ``intersect`` and ``union``.
      neighbors: Neighbour count of ``minimal``.
      axis_convention: Passed to the rotation axis, ``"right_handed"`` or ``"psa"``.

  Returns:
      :class:`PairwisePSAResult` with batched arrays of shape (N, …).

  """
  x_ref = jnp.asarray(x_ref)
  x_def = jnp.asarray(x_def)
  if x_ref.shape != x_def.shape or x_ref.ndim != 2 or x_ref.shape[1] != 3:
    msg = "x_ref and x_def must be (N, 3) with the same shape"
    raise ValueError(msg)
  if weight_matrix is not None and weights != "linear":
    msg = f"give either weight_matrix or weights={weights!r}, not both"
    raise ValueError(msg)

  if align_kabsch:
    r, t = kabsch_rotation_translation(x_def, x_ref, weights=align_weights)
    x_def = apply_rigid(x_def, r, t)

  if weight_matrix is None:
    weight_matrix = _weights(x_ref, x_def, weights, r_inner, r_outer, radius, neighbors)

  ei, ej, ew = edges_from_dense_weight_matrix(weight_matrix)
  f = deformation_gradient_per_site(
    x_ref,
    x_def,
    ei,
    ej,
    ew,
    ridge_eps=ridge_eps,
  )
  return PairwisePSAResult(
    x_ref=x_ref,
    x_def=x_def,
    deformation_gradient=f,
    edges_i=ei,
    edges_j=ej,
    edge_weights=ew,
    **strain_readouts(f, axis_convention=axis_convention),
  )


def _labels(table: SiteTable, index: np.ndarray) -> SiteLabels:
  return SiteLabels(*(getattr(table, name)[index] for name in _LABEL_FIELDS))


def _position_index(ref: SiteTable, deformed: SiteTable, chain_map: Mapping[str, str]) -> np.ndarray:
  """Pair row ``i`` with row ``i``, refusing unless both are the same atom of the same residue."""
  if len(ref) != len(deformed):
    msg = (
      f"pairing='position' needs the same number of sites in both files ({len(ref)} vs {len(deformed)}); "
      "use pairing='sequence' if they differ"
    )
    raise ValueError(msg)
  mapped = np.array([chain_map.get(str(c), str(c)) for c in ref.chain], dtype=str)
  columns = [
    np.stack([chain, table.number.astype(str), table.icode, table.atom_name], axis=1)
    for chain, table in ((mapped, ref), (deformed.chain, deformed))
  ]
  different = np.flatnonzero((columns[0] != columns[1]).any(axis=1))
  if different.size:
    i = int(different[0])
    first, second = ("/".join(rows[i]) for rows in columns)
    msg = (
      f"{different.size} of {len(ref)} rows are not the same residue and atom in the two files "
      f"(first: row {i}, reference {first!r}, deformed {second!r}, as chain/number/insertion code/atom). "
      "Use pairing='sequence', or a chain_map if only the chain names differ."
    )
    raise ValueError(msg)
  return np.arange(len(ref))


def run_pairwise_psa_from_structures(
  ref_path: str,
  def_path: str,
  *,
  selection: Selection = "CA",
  chains: list[str] | None = None,
  chain_map: Mapping[str, str] | None = None,
  pairing: Literal["sequence", "position"] = "sequence",
  residues: ResidueRule = "psa",
  altloc: AltlocRule = "psa",
  ref_model: int = 0,
  def_model: int = 0,
  **kwargs: Any,
) -> PairwisePSAResult:
  """Load two structure files, match their sites and run PSA.

  Requires **proxide** (install from source; see README), and Biopython
  (``pip install 'psax[match]'``) unless ``pairing="position"``.

  Args:
      ref_path: Reference structure, PDB or mmCIF.
      def_path: Deformed structure.
      selection: Which atoms are sites; see :func:`psax.io.sites.load_sites`.
      chains: Reference chain names to keep; all if None. The deformed file is restricted to
          the chains these pair with.
      chain_map: ``{reference chain name: deformed chain name}``; never changed.
      pairing: ``"sequence"`` (default, see :func:`psax.alignment.matching.match_sites`) or
          ``"position"``, which pairs rows in order and refuses unless chain, number,
          insertion code and atom name agree.
      residues: Which residues count; see :func:`psax.io.sites.load_sites`.
      altloc: What alternate locations do; see :func:`psax.io.sites.load_sites`.
      ref_model: Model of the reference file, counted from 0.
      def_model: Model of the deformed file, counted from 0.
      **kwargs: Passed to :func:`run_pairwise_psa`.

  Returns:
      :class:`PairwisePSAResult`, one row per matched site, with labels for both files.

  """
  if pairing not in ("sequence", "position"):
    msg = f"pairing must be 'sequence' or 'position', got {pairing!r}"
    raise ValueError(msg)
  if chains is not None and not all(isinstance(c, str) for c in chains):
    msg = f"chains are named by letter (for example ['A']), got {chains!r}"
    raise TypeError(msg)
  mapping = dict(chain_map or {})
  options = {"selection": selection, "residues": residues, "altloc": altloc}
  ref = load_sites(ref_path, chains=chains, model=ref_model, **options)
  def_chains = None if chains is None else [mapping.get(c, c) for c in chains]
  if chains is not None:
    mapping = {a: b for a, b in mapping.items() if a in chains}
  deformed = load_sites(def_path, chains=def_chains, model=def_model, **options)

  if pairing == "sequence":
    matched = match_sites(ref, deformed, chain_map=mapping)
    ref_index, def_index = matched.ref_index, matched.def_index
    report = {
      "chain_pairs": matched.chain_pairs,
      "unmatched_ref_chains": matched.unmatched_ref_chains,
      "unmatched_def_chains": matched.unmatched_def_chains,
    }
  else:
    ref_index = def_index = _position_index(ref, deformed, mapping)
    report = {"chain_pairs": tuple(dict.fromkeys(zip(ref.chain.tolist(), deformed.chain.tolist())))}

  # Files give float32; widened here so that float64, when enabled in JAX, applies to every step.
  result = run_pairwise_psa(
    ref.coords[ref_index].astype(np.float64), deformed.coords[def_index].astype(np.float64), **kwargs
  )
  return replace(
    result,
    ref_labels=_labels(ref, ref_index),
    def_labels=_labels(deformed, def_index),
    ref_dropped=ref.dropped,
    def_dropped=deformed.dropped,
    **report,
  )


def run_pairwise_psa_batched_shared_graph(
  x_ref: jnp.ndarray | np.ndarray,
  x_def: jnp.ndarray | np.ndarray,
  *,
  weight_matrix: np.ndarray,
  ridge_eps: float = 0.0,
  align_kabsch: bool = False,
  align_weights: jnp.ndarray | np.ndarray | None = None,
  axis_convention: str = "right_handed",
) -> PairwisePSABatchResult:
  """Same as :func:`run_pairwise_psa`, but ``vmapped`` over batch ``B`` with **one shared** graph.

  Use this when every sample uses the **same** connectivity / dense weight mask ``(N, N)``
  (e.g. fixed neighbor list), and only coordinates change per batch index.

  Args:
      x_ref: ``(B, N, 3)``.
      x_def: ``(B, N, 3)``.
      weight_matrix: Shared ``(N, N)`` nonnegative weights (diagonal ignored).

  """
  x_ref = jnp.asarray(x_ref)
  x_def = jnp.asarray(x_def)
  if x_ref.ndim != 3 or x_def.ndim != 3 or x_ref.shape != x_def.shape:
    msg = "x_ref and x_def must be (B, N, 3) with identical shapes"
    raise ValueError(msg)

  if align_kabsch:
    r, t = jax_vmap_kabsch_pairs(x_ref, x_def, align_weights)
    x_def = jax_vmap_apply_rigid(x_def, r, t)

  ei, ej, ew = edges_from_dense_weight_matrix(weight_matrix)
  f = deformation_gradient_per_site_vmap_pairs(
    x_ref,
    x_def,
    ei,
    ej,
    ew,
    edge_batch_mode="shared",
    ridge_eps=ridge_eps,
  )
  return PairwisePSABatchResult(
    x_ref=x_ref,
    x_def=x_def,
    deformation_gradient=f,
    edges_i=ei,
    edges_j=ej,
    edge_weights=ew,
    **strain_readouts(f, axis_convention=axis_convention),
  )


def jax_vmap_kabsch_pairs(
  x_ref: jnp.ndarray,
  x_def: jnp.ndarray,
  align_weights: jnp.ndarray | np.ndarray | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Batched weighted Kabsch: for each ``b``, the ``(R, t)`` that moves ``x_def[b]`` onto ``x_ref[b]``."""
  vw = align_weights
  if vw is not None:
    vw = jnp.asarray(vw)
    if vw.ndim == 1:
      vw = jnp.broadcast_to(vw, (x_ref.shape[0], x_ref.shape[1]))

  def one(
    xr: jnp.ndarray,
    xd: jnp.ndarray,
    w: jnp.ndarray | None,
  ) -> tuple[jnp.ndarray, jnp.ndarray]:
    return kabsch_rotation_translation(xd, xr, weights=w)

  if vw is None:
    return jax.vmap(lambda xr, xd: one(xr, xd, None))(x_ref, x_def)
  return jax.vmap(one, in_axes=(0, 0, 0))(x_ref, x_def, vw)


def jax_vmap_apply_rigid(
  coords: jnp.ndarray,
  r: jnp.ndarray,
  t: jnp.ndarray,
) -> jnp.ndarray:
  """Apply batched rigid transforms ``(R_b, t_b)`` to rows of ``coords[b]``."""
  return jax.vmap(apply_rigid)(coords, r, t)
