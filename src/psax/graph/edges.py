"""Build directed edge lists from dense weight matrices (outside hot JIT paths)."""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp


def require_weight_matrix(weight_matrix: np.ndarray, n_sites: int | None = None) -> np.ndarray:
  """``weight_matrix`` as float64, if it is square (``n_sites`` wide), finite and not negative.

  Raises:
      ValueError: otherwise, since a pair with such a weight would be dropped without a word.

  """
  w = np.asarray(weight_matrix, dtype=np.float64)
  n = n_sites if n_sites is not None else (w.shape[0] if w.ndim else 0)
  if w.shape != (n, n):
    msg = f"weight_matrix must have shape ({n}, {n}), got {w.shape}"
    raise ValueError(msg)
  if not np.isfinite(w).all():
    msg = "weight_matrix must be finite"
    raise ValueError(msg)
  if (w < 0).any():
    msg = "weight_matrix must not be negative; give 0 to a pair that is not a neighbour"
    raise ValueError(msg)
  return w


def edges_from_dense_weight_matrix(
  weight_matrix: np.ndarray,
  *,
  min_weight: float = 0.0,
  exclude_self: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Directed edges (i -> j) with nonzero weight.

  For each pair (i, j) with i != j and W_ij > min_weight, emit one edge contributing
  to site ``i``'s neighborhood sum (matches PSA ``intermediate_matrixes`` iteration
  over weight dict keys). Edges are in row-major order.

  Args:
      weight_matrix: (N, N) numpy array.
      min_weight: Threshold for active edges.
      exclude_self: If True, skip diagonal entries.

  Returns:
      edges_i, edges_j, w: 1D arrays of length E, JAX arrays.

  """
  w = require_weight_matrix(weight_matrix)
  active = w > min_weight
  if exclude_self:
    np.fill_diagonal(active, False)
  ei, ej = np.nonzero(active)
  if ei.size == 0:
    msg = (
      "no pair of sites has a weight above the threshold, so every site would have no neighbour; "
      "check the cutoff, the neighbour count or the weight matrix"
    )
    raise ValueError(msg)
  return (
    jnp.array(ei, dtype=jnp.int32),
    jnp.array(ej, dtype=jnp.int32),
    jnp.array(w[ei, ej], dtype=jnp.float64),
  )
