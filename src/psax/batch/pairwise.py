"""``vmap`` layouts for per-site deformation gradients over many ref–def pairs.

The core kernel :func:`psax.core.deformation.deformation_gradient_per_site` operates on a
**single** structure pair: ``x_ref``, ``x_def`` of shape ``(N, 3)`` plus a directed edge list.

This module documents and implements the two common batching patterns:

1. **Aligned pairs** — batch dimension ``B`` where sample ``b`` is
   ``(x_ref[b], x_def[b])`` with the **same** ``N`` (and usually the same graph).
2. **Ref × design grid** — every combination of a batch of reference frames with a batch
   of design frames, **only** meaningful when the **same** edge/weight graph applies to
   every evaluation (fixed connectivity / mask).

If each sample has a **different** number of edges, you must either pad/mask to a fixed
``E`` or use :func:`psax.utils.safe_map` with a Python loop outside ``jit``.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp

from psax.core.deformation import SolverMethod, deformation_gradient_per_site

EdgeBatchMode = Literal["shared", "per_pair"]


def _require_pairs(x_ref: jnp.ndarray, x_def: jnp.ndarray) -> None:
  if x_ref.shape[0] == 0 or x_def.shape[0] == 0:
    msg = f"there are no pairs to compute: x_ref has shape {x_ref.shape}, x_def {x_def.shape}"
    raise ValueError(msg)


def pairwise_vmap_in_axes(
  edge_batch_mode: EdgeBatchMode,
) -> tuple[int | None, int | None, int | None, int | None, int | None]:
  """Return ``in_axes`` for :func:`jax.vmap` over :func:`~psax.core.deformation.deformation_gradient_per_site`.

  - ``shared``: one graph ``(edges_i, edges_j, edge_weights)`` reused for every pair.
  - ``per_pair``: independent edges per batch row, all with the **same** edge count ``E``
    (pad/mask if needed).

  """
  if edge_batch_mode == "shared":
    return (0, 0, None, None, None)
  if edge_batch_mode == "per_pair":
    return (0, 0, 0, 0, 0)
  msg = f"Unknown edge_batch_mode: {edge_batch_mode!r}"
  raise ValueError(msg)


def deformation_gradient_per_site_vmap_pairs(
  x_ref: jnp.ndarray,
  x_def: jnp.ndarray,
  edges_i: jnp.ndarray,
  edges_j: jnp.ndarray,
  edge_weights: jnp.ndarray,
  *,
  edge_batch_mode: EdgeBatchMode = "shared",
  ridge_eps: float = 0.0,
  method: SolverMethod = "solve",
  rcond: float | None = None,
  return_diagnostics: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
  """Apply ``vmap`` over batch pairs for :func:`~psax.core.deformation.deformation_gradient_per_site`.

  Args:
      x_ref: ``(B, N, 3)`` or ``(N, 3)`` (no batch).
      x_def: Same leading shape as ``x_ref``.
      edges_i, edges_j, edge_weights: Either shared ``(E,)`` or batched ``(B, E)`` when
          ``edge_batch_mode='per_pair'``.
      edge_batch_mode: ``shared`` (default) or ``per_pair``.
      ridge_eps, method, rcond, return_diagnostics: Forwarded to the core (static for ``jit``).

  Returns:
      ``F`` with shape ``(B, N, 3, 3)``, or tuple with diagnostics of matching batch shape.

  """
  fn = partial(
    deformation_gradient_per_site,
    ridge_eps=ridge_eps,
    method=method,
    rcond=rcond,
    return_diagnostics=return_diagnostics,
  )
  in_axes = pairwise_vmap_in_axes(edge_batch_mode)
  _require_pairs(x_ref, x_def)
  vmapped = jax.vmap(fn, in_axes=in_axes)
  return vmapped(x_ref, x_def, edges_i, edges_j, edge_weights)


def deformation_gradient_per_site_batched_edges(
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
  """Alias for ``edge_batch_mode='per_pair'`` — batched ``(B, E)`` edge arrays."""
  return deformation_gradient_per_site_vmap_pairs(
    x_ref,
    x_def,
    edges_i,
    edges_j,
    edge_weights,
    edge_batch_mode="per_pair",
    ridge_eps=ridge_eps,
    method=method,
    rcond=rcond,
    return_diagnostics=return_diagnostics,
  )


def deformation_gradient_per_site_grid_ref_design(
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
  """Cross-product ``vmap``: outputs for every ``(ref[b_r], design[b_d])`` with **shared** edges.

  Args:
      x_ref: ``(B_ref, N, 3)``.
      x_def: ``(B_design, N, 3)``.
      edges_i, edges_j, edge_weights: Shared ``(E,)`` graph.

  Returns:
      ``F`` of shape ``(B_ref, B_design, N, 3, 3)`` (or batched diagnostics dict values).

  Note:
      ``return_diagnostics=True`` is not supported for this nested map; use aligned-pair
      :func:`deformation_gradient_per_site_vmap_pairs` instead.

  """
  if return_diagnostics:
    msg = "return_diagnostics is not supported for grid_ref_design; use vmap_pairs"
    raise ValueError(msg)
  fn = partial(
    deformation_gradient_per_site,
    ridge_eps=ridge_eps,
    method=method,
    rcond=rcond,
    return_diagnostics=False,
  )

  _require_pairs(x_ref, x_def)

  def one_row(xr: jnp.ndarray) -> jnp.ndarray | tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    return jax.vmap(lambda xd: fn(xr, xd, edges_i, edges_j, edge_weights))(x_def)

  return jax.vmap(one_row)(x_ref)
