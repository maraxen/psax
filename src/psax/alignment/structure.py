"""Kabsch rigid alignment (optimal rotation + translation) in JAX."""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
from jax import jit


@partial(jit)
def _kabsch_weighted(
  p: jnp.ndarray,
  q: jnp.ndarray,
  weights: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Weighted Kabsch: rows (N,3), minimize sum_i w_i ||q_i - p_i R^T - t||^2."""
  w = weights / jnp.sum(weights)
  p_bar = jnp.sum(w[:, None] * p, axis=0)
  q_bar = jnp.sum(w[:, None] * q, axis=0)
  pc = p - p_bar
  qc = q - q_bar
  sqrt_w = jnp.sqrt(w)[:, None]
  # Covariance H = sum_i w_i p_ci^T q_ci  <=>  (sqrt_w * pc).T @ (sqrt_w * qc)
  h = (sqrt_w * pc).T @ (sqrt_w * qc)
  u, _s, vh = jnp.linalg.svd(h, full_matrices=True)
  # Row-vector Procrustes: H = Pc.T @ Qc  =>  R = Vh.T @ U.T; flip last singular vector if reflection.
  det_uv = jnp.linalg.det(vh.T @ u.T)
  flip = jnp.where(det_uv < 0, -1.0, 1.0)
  vh_adj = vh.at[-1, :].set(flip * vh[-1, :])
  r = vh_adj.T @ u.T
  t = q_bar - p_bar @ r.T
  return r, t


def kabsch_rotation_translation(
  p: jnp.ndarray,
  q: jnp.ndarray,
  weights: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Optimal R, t with rows (N, 3); ``q_hat = p @ R.T + t``."""
  if p.ndim != 2 or p.shape[1] != 3:
    msg = "p, q must be (N, 3)"
    raise ValueError(msg)
  if p.shape != q.shape:
    msg = "p and q must have the same shape"
    raise ValueError(msg)
  n = p.shape[0]
  if weights is None:
    w = jnp.ones((n,), dtype=p.dtype) / float(n)
  else:
    w = weights
  return _kabsch_weighted(p, q, w)


@partial(jit)
def apply_rigid(coords: jnp.ndarray, r: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
  """Apply ``x' = x @ R.T + t`` for rows of coords (N, 3)."""
  return coords @ r.T + t


@partial(jit)
def kabsch_rmsd_weighted(
  p: jnp.ndarray,
  q: jnp.ndarray,
  weights: jnp.ndarray,
) -> jnp.ndarray:
  """RMSD after optimal superposition."""
  r, t = _kabsch_weighted(p, q, weights)
  q_hat = apply_rigid(p, r, t)
  diff = q - q_hat
  w = weights / jnp.sum(weights)
  return jnp.sqrt(jnp.sum(w * jnp.sum(diff**2, axis=-1)))


def kabsch_rmsd(
  p: jnp.ndarray,
  q: jnp.ndarray,
  weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """RMSD after Kabsch; uniform weights if ``weights`` is None."""
  n = p.shape[0]
  if weights is None:
    w = jnp.ones((n,), dtype=p.dtype)
  else:
    w = weights
  return kabsch_rmsd_weighted(p, q, w)
