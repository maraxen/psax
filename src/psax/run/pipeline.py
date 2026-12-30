"""Pure-Python PSA pipeline: weights → edges → per-site F and strain readouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from psax.alignment.structure import apply_rigid, kabsch_rotation_translation
from psax.core.deformation import deformation_gradient_per_site
from psax.core.strain import green_lagrange_strain, principal_strain_eigenvalues
from psax.batch.pairwise import deformation_gradient_per_site_vmap_pairs
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.io.loading import PSAStructure, load_structure
from psax.weights.pairwise import linear_weights_two_structure_average


@dataclass(frozen=True)
class PairwisePSABatchResult:
  """Outputs for ``B`` aligned pairs, shapes leading with ``(B, N, …)``."""

  x_ref: jnp.ndarray
  x_def: jnp.ndarray
  deformation_gradient: jnp.ndarray
  green_lagrange_strain: jnp.ndarray
  principal_strain_eigenvalues: jnp.ndarray

  def as_numpy_dict(self) -> dict[str, np.ndarray]:
    return {
      "x_ref": np.asarray(self.x_ref),
      "x_def": np.asarray(self.x_def),
      "deformation_gradient": np.asarray(self.deformation_gradient),
      "green_lagrange_strain": np.asarray(self.green_lagrange_strain),
      "principal_strain_eigenvalues": np.asarray(self.principal_strain_eigenvalues),
    }


@dataclass(frozen=True)
class PairwisePSAResult:
  """Outputs from one reference–deformed pair with a shared weight graph."""

  x_ref: jnp.ndarray
  x_def: jnp.ndarray
  deformation_gradient: jnp.ndarray
  green_lagrange_strain: jnp.ndarray
  principal_strain_eigenvalues: jnp.ndarray

  def as_numpy_dict(self) -> dict[str, np.ndarray]:
    """Arrays as ``numpy`` (float64), suitable for ``np.savez``."""
    return {
      "x_ref": np.asarray(self.x_ref),
      "x_def": np.asarray(self.x_def),
      "deformation_gradient": np.asarray(self.deformation_gradient),
      "green_lagrange_strain": np.asarray(self.green_lagrange_strain),
      "principal_strain_eigenvalues": np.asarray(self.principal_strain_eigenvalues),
    }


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
) -> PairwisePSAResult:
  """Compute per-site **F**, Green–Lagrange strain, and principal strain eigenvalues.

  If ``weight_matrix`` is omitted, builds the **two-structure average** linear decay
  weights (same convention as :func:`linear_weights_two_structure_average`).

  When ``align_kabsch`` is True, aligns ``x_def`` onto ``x_ref`` (weighted Kabsch)
  before PSA. Alignment uses uniform weights unless ``align_weights`` is given.

  Args:
      x_ref: Reference coordinates (N, 3).
      x_def: Deformed coordinates (N, 3), same length as ``x_ref``.
      weight_matrix: Optional dense (N, N) nonnegative weights (diagonal ignored).
      r_inner, r_outer: Linear decay radii if weights are computed automatically.
      ridge_eps: Tikhonov on each site's D matrix (passed to the solver).
      align_kabsch: If True, superpose deformed onto reference first.
      align_weights: Optional (N,) positive weights for Kabsch.

  Returns:
      :class:`PairwisePSAResult` with batched arrays of shape (N, …).

  """
  x_ref = jnp.asarray(x_ref)
  x_def = jnp.asarray(x_def)
  if x_ref.shape != x_def.shape or x_ref.ndim != 2 or x_ref.shape[1] != 3:
    msg = "x_ref and x_def must be (N, 3) with the same shape"
    raise ValueError(msg)

  if align_kabsch:
    r, t = kabsch_rotation_translation(x_def, x_ref, weights=align_weights)
    x_def = apply_rigid(x_def, r, t)

  if weight_matrix is None:
    w_jax = linear_weights_two_structure_average(x_ref, x_def, r_inner, r_outer)
    weight_matrix = np.asarray(w_jax, dtype=np.float64)

  ei, ej, ew = edges_from_dense_weight_matrix(weight_matrix)
  f = deformation_gradient_per_site(
    x_ref,
    x_def,
    ei,
    ej,
    ew,
    ridge_eps=ridge_eps,
  )
  e_gl = green_lagrange_strain(f)

  lam = principal_strain_eigenvalues(e_gl)

  return PairwisePSAResult(
    x_ref=x_ref,
    x_def=x_def,
    deformation_gradient=f,
    green_lagrange_strain=e_gl,
    principal_strain_eigenvalues=lam,
  )


def _require_same_residues(s_ref: PSAStructure, s_def: PSAStructure) -> None:
  """Raise unless row ``i`` has the same chain name, number and insertion code in both."""
  identity = [
    np.stack([s.chain_id, np.asarray(s.residue_index).astype(str), s.insertion_code], axis=1)
    for s in (s_ref, s_def)
  ]
  different = np.flatnonzero((identity[0] != identity[1]).any(axis=1))
  if different.size:
    i = int(different[0])
    first, second = ("/".join(rows[i]) for rows in identity)
    msg = (
      f"{different.size} of {len(identity[0])} rows are not the same residue in the two files "
      f"(first: row {i}, reference {first!r}, deformed {second!r}, as chain/number/insertion code). "
      "Sites are paired by position, so the rows must agree."
    )
    raise ValueError(msg)


def run_pairwise_psa_from_structures(
  ref_path: str,
  def_path: str,
  *,
  selection: Literal["CA", "backbone"] = "CA",
  chains: list[int] | None = None,
  **kwargs: Any,
) -> PairwisePSAResult:
  """Load two structures with :func:`psax.io.loading.load_structure` and run PSA.

  Requires **proxide** (install from source; see README). See :func:`run_pairwise_psa` for kwargs.

  """
  s_ref = load_structure(ref_path, selection=selection, chains=chains)
  s_def = load_structure(def_path, selection=selection, chains=chains)
  n_ref = int(s_ref.coordinates.shape[0])
  n_def = int(s_def.coordinates.shape[0])
  if n_ref != n_def:
    msg = (
      f"Reference and deformed structures must have the same number of selected "
      f"residues after masking ({n_ref} vs {n_def}). Use alignment workflows "
      f"elsewhere if sequences differ."
    )
    raise ValueError(msg)
  _require_same_residues(s_ref, s_def)
  return run_pairwise_psa(s_ref.coordinates, s_def.coordinates, **kwargs)


def run_pairwise_psa_batched_shared_graph(
  x_ref: jnp.ndarray | np.ndarray,
  x_def: jnp.ndarray | np.ndarray,
  *,
  weight_matrix: np.ndarray,
  ridge_eps: float = 0.0,
  align_kabsch: bool = False,
  align_weights: jnp.ndarray | np.ndarray | None = None,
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
  e_gl = jax.vmap(green_lagrange_strain)(f)
  lam = jax.vmap(principal_strain_eigenvalues)(e_gl)
  return PairwisePSABatchResult(
    x_ref=x_ref,
    x_def=x_def,
    deformation_gradient=f,
    green_lagrange_strain=e_gl,
    principal_strain_eigenvalues=lam,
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
