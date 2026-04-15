"""Dense pairwise weights (JAX), matching Sartori-Lab/PSA conventions where noted."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def linear_decay_weights(
  coordinates: jnp.ndarray,
  r_inner: float,
  r_outer: float,
) -> jnp.ndarray:
  """Linear decay between ``r_inner`` and ``r_outer`` (same as ``old_psa.weights.linear_weights``)."""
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


def minimal_knn_weights(xyz: np.ndarray, k: int) -> np.ndarray:
  """Numpy k-nearest-neighbor weights (reference structure only), matching PSA ``minimal_weights``."""
  xyz = np.asarray(xyz, dtype=np.float64)
  n = xyz.shape[0]
  d2 = np.sum((xyz[:, None, :] - xyz[None, :, :]) ** 2, axis=-1)
  np.fill_diagonal(d2, np.inf)
  w = np.zeros((n, n), dtype=np.float64)
  for i in range(n):
    nn = np.argsort(d2[i])[:k]
    w[i, nn] = 1.0
  return w
