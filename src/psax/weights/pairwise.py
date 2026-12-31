"""Dense pairwise weights (JAX), matching Sartori-Lab/PSA conventions where noted."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def require_ordered_radii(r_inner: float, r_outer: float) -> None:
  """Require finite ``r_inner`` below ``r_outer``; traced values are not looked at.

  The weight is ``1 - (d - r_inner) / (r_outer - r_inner)``, clipped to [0, 1]. Swapped radii
  give a weight that grows with distance; equal radii give 0 / 0 at ``d == r_outer``.

  Raises:
      ValueError: otherwise.

  """
  if isinstance(r_inner, jax.core.Tracer) or isinstance(r_outer, jax.core.Tracer):
    return
  if not (np.isfinite(r_inner) and r_inner < r_outer):
    msg = f"linear weights need r_inner < r_outer, got r_inner={r_inner} and r_outer={r_outer}"
    raise ValueError(msg)


def linear_decay_weights(
  coordinates: jnp.ndarray,
  r_inner: float,
  r_outer: float,
) -> jnp.ndarray:
  """Linear decay between ``r_inner`` and ``r_outer`` (same as ``old_psa.weights.linear_weights``)."""
  require_ordered_radii(r_inner, r_outer)
  diffs = coordinates[:, None, :] - coordinates[None, :, :]
  distances = jnp.linalg.norm(diffs, axis=-1)
  weights = (distances - r_inner) / (r_outer - r_inner)
  weights = 1.0 - weights
  return jnp.maximum(0.0, jnp.minimum(1.0, weights))


def linear_weights_two_structure_average(
  x_ref: jnp.ndarray,
  x_def: jnp.ndarray,
  r_inner: float,
  r_outer: float,
) -> jnp.ndarray:
  """Average of per-structure linear weights (see PSA ``linear_weights_fast`` over ``xyz_list``)."""
  return (linear_decay_weights(x_ref, r_inner, r_outer) + linear_decay_weights(x_def, r_inner, r_outer)) / 2.0


def binary_radius_weights(coordinates: jnp.ndarray, radius: float) -> jnp.ndarray:
  """Symmetric 0/1 weights: 1 if distance < radius (off-diagonal convention: includes self at 0)."""
  diffs = coordinates[:, None, :] - coordinates[None, :, :]
  distances = jnp.linalg.norm(diffs, axis=-1)
  return jnp.where(distances < radius, 1.0, 0.0)


def intersect_binary_weights(x_ref: jnp.ndarray, x_def: jnp.ndarray, radius: float) -> jnp.ndarray:
  """Intersection of binary radius graphs (pair must be neighbors in both structures)."""
  b1 = binary_radius_weights(x_ref, radius)
  b2 = binary_radius_weights(x_def, radius)
  return jnp.minimum(b1, b2)


def union_binary_weights(x_ref: jnp.ndarray, x_def: jnp.ndarray, radius: float) -> jnp.ndarray:
  """Union of binary radius graphs."""
  b1 = binary_radius_weights(x_ref, radius)
  b2 = binary_radius_weights(x_def, radius)
  return jnp.maximum(b1, b2)


def minimal_knn_weights(xyz: np.ndarray, k: int, *, ties: str = "psa") -> np.ndarray:
  """Numpy k-nearest-neighbor weights (reference structure only), as PSA ``minimal_weights``.

  With ``ties="psa"`` (default) a site takes one neighbour, the first by index, for each of
  its ``k`` smallest distinct distances, and none at distance zero, as PSA does. With
  ``ties="index"`` it takes ``k`` neighbours, equal distances included, ordered by index.
  Where fewer than ``k`` are available, those that exist are taken.
  """
  if ties not in ("psa", "index"):
    msg = f"ties must be 'psa' or 'index', got {ties!r}"
    raise ValueError(msg)
  if k < 1:
    msg = f"the neighbour count must be at least 1, got {k}"
    raise ValueError(msg)
  xyz = np.asarray(xyz, dtype=np.float64)
  n = xyz.shape[0]
  d2 = np.sum((xyz[:, None, :] - xyz[None, :, :]) ** 2, axis=-1)
  np.fill_diagonal(d2, np.inf)
  if ties == "psa":
    d2[d2 == 0] = np.inf
  order = np.argsort(d2, axis=1, kind="stable")
  ranked = np.take_along_axis(d2, order, axis=1)
  new = np.isfinite(ranked)
  if ties == "psa":
    new[:, 1:] &= ranked[:, 1:] != ranked[:, :-1]
  chosen = new & (np.cumsum(new, axis=1) <= k)
  w = np.zeros((n, n), dtype=np.float64)
  np.put_along_axis(w, order, chosen.astype(np.float64), axis=1)
  return w
