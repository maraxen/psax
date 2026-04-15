"""Build directed edge lists from dense weight matrices (outside hot JIT paths)."""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp


def edges_from_dense_weight_matrix(
  weight_matrix: np.ndarray,
  *,
  min_weight: float = 0.0,
  exclude_self: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Directed edges (i -> j) with nonzero weight.

  For each pair (i, j) with i != j and W_ij > min_weight, emit one edge contributing
  to site ``i``'s neighborhood sum (matches PSA ``intermediate_matrixes`` iteration
  over weight dict keys).

  Args:
      weight_matrix: (N, N) numpy array.
      min_weight: Threshold for active edges.
      exclude_self: If True, skip diagonal entries.

  Returns:
      edges_i, edges_j, w: 1D arrays of length E, JAX arrays.

  """
  w = np.asarray(weight_matrix, dtype=np.float64)
  n = w.shape[0]
  ei, ej, ww = [], [], []
  for i in range(n):
    for j in range(n):
      if exclude_self and i == j:
        continue
      if w[i, j] > min_weight:
        ei.append(i)
        ej.append(j)
        ww.append(w[i, j])
  if not ei:
    return (
      jnp.zeros((0,), dtype=jnp.int32),
      jnp.zeros((0,), dtype=jnp.int32),
      jnp.zeros((0,), dtype=jnp.float64),
    )
  return (
    jnp.array(ei, dtype=jnp.int32),
    jnp.array(ej, dtype=jnp.int32),
    jnp.array(ww, dtype=jnp.float64),
  )
