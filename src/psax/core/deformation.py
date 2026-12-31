"""Per-site deformation gradient from weighted bond vectors (Sartori-Lab/PSA / Zimmerman-style)."""

from __future__ import annotations

from functools import partial
from typing import Literal

import jax.numpy as jnp
from jax import jit

from jax import ops as jax_ops

from psax.core.solvers import batch_condition_numbers, solve_deformation_batch, symmetrize_3x3

SolverMethod = Literal["solve", "lstsq", "svd"]


@partial(
  jit,
  static_argnames=("ridge_eps", "method", "rcond", "return_diagnostics"),
)
def deformation_gradient_per_site(
  x_ref: jnp.ndarray,
  x_def: jnp.ndarray,
  edges_i: jnp.ndarray,
  edges_j: jnp.ndarray,
  edge_weights: jnp.ndarray,
  *,
  ridge_eps: float = 0.0,
  method: SolverMethod = "solve",
  rcond: float | None = None,
  return_diagnostics: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
  """Deformation gradient F_i at each site (Sartori ``elastic.deformation_gradient``).

  Accumulates D_i = sum_j w_ij dX_ij dX_ij^T, A_i = sum_j w_ij dx_ij dX_ij^T and solves
  D_i.T @ Y = A_i.T, F_i = Y.T.

  Args:
      x_ref: Reference coordinates (N, 3).
      x_def: Deformed coordinates (N, 3).
      edges_i, edges_j, edge_weights: Directed edges and weights.
      ridge_eps: Tikhonov on D_i^T before linear solve.
      method: ``solve`` (default), ``lstsq``, or ``svd`` pseudoinverse.
      rcond: Cutoff for ``lstsq`` / ``svd`` paths.
      return_diagnostics: If True, also return cond numbers per site.

  Returns:
      F of shape (N, 3, 3), or ``(F, {"cond_D": ...})`` if diagnostics requested.

  """
  num_sites = x_ref.shape[0]
  if num_sites == 0:  # shapes are static, so these are decided while tracing
    msg = "there are no sites to compute"
    raise ValueError(msg)
  if edges_i.shape[0] == 0:
    msg = "no edges: every site would have no neighbour"
    raise ValueError(msg)
  d_x = x_ref[edges_j] - x_ref[edges_i]
  d_x_def = x_def[edges_j] - x_def[edges_i]
  w = edge_weights[:, None, None]
  outer_ref = d_x[:, :, None] * d_x[:, None, :]
  outer_mix = d_x_def[:, :, None] * d_x[:, None, :]
  d_acc = jax_ops.segment_sum(w * outer_ref, edges_i, num_segments=num_sites)
  a_acc = jax_ops.segment_sum(w * outer_mix, edges_i, num_segments=num_sites)
  d_sym = symmetrize_3x3(d_acc)
  f = solve_deformation_batch(
    d_sym,
    a_acc,
    ridge_eps=ridge_eps,
    method=method,
    rcond=rcond,
  )
  if return_diagnostics:
    cond = batch_condition_numbers(d_sym)
    return f, {"cond_D": cond}
  return f
