"""Linear solvers for per-site D @ F.T = A.T (same as D.T @ Y = A.T with Y = F.T)."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def symmetrize_3x3(d: jnp.ndarray) -> jnp.ndarray:
  """Return (D + D.T) / 2 for batched (..., 3, 3)."""
  return 0.5 * (d + jnp.swapaxes(d, -1, -2))


def condition_number_3x3(d: jnp.ndarray) -> jnp.ndarray:
  """``sigma_max / sigma_min`` from SVD; clip min singular value for stability."""
  # d: (..., 3, 3)
  s = jnp.linalg.svd(d, compute_uv=False)
  smax = s[..., 0]
  smin = jnp.maximum(s[..., -1], 1e-15)
  return smax / smin


def solve_deformation_row(
  d: jnp.ndarray,
  a: jnp.ndarray,
  ridge_eps: float,
  method: str,
  rcond: float | None,
) -> jnp.ndarray:
  """Solve D.T @ Y = A.T for Y, return F = Y.T.

  Args:
      d: (3, 3) accumulation matrix D_i (symmetric PSD in exact arithmetic).
      a: (3, 3) accumulation matrix A_i.
      ridge_eps: Added to D.T before inversion (Tikhonov on normal equations side).
      method: ``solve`` | ``lstsq`` | ``svd``.
      rcond: Relative cutoff for ``svd`` pseudoinverse (default ``1e-15``).

  """
  d_sym = symmetrize_3x3(d)
  dt = jnp.swapaxes(d_sym, -1, -2)
  eye = jnp.eye(3, dtype=dt.dtype)
  dt_reg = dt + ridge_eps * eye
  at = jnp.swapaxes(a, -1, -2)

  if method == "solve":
    y = jnp.linalg.solve(dt_reg, at)
  elif method == "lstsq":
    y, *_ = jnp.linalg.lstsq(dt_reg, at, rcond=None if rcond is None else rcond)
  elif method == "svd":
    rc = 1e-15 if rcond is None else rcond
    u, s, vh = jnp.linalg.svd(dt_reg, full_matrices=True)
    s_inv = jnp.where(s > rc * jnp.max(s), 1.0 / s, 0.0)
    pinv = (vh.T * s_inv) @ u.T
    y = pinv @ at
  else:
    msg = f"Unknown method {method!r}"
    raise ValueError(msg)

  return jnp.swapaxes(y, -1, -2)


_solve_vmap = jax.vmap(solve_deformation_row, in_axes=(0, 0, None, None, None))


def solve_deformation_batch(
  d_batch: jnp.ndarray,
  a_batch: jnp.ndarray,
  *,
  ridge_eps: float = 0.0,
  method: str = "solve",
  rcond: float | None = None,
) -> jnp.ndarray:
  """Batched (N, 3, 3) D and A -> (N, 3, 3) F."""
  return _solve_vmap(d_batch, a_batch, ridge_eps, method, rcond)


_vcond = jax.vmap(condition_number_3x3)


def batch_condition_numbers(d_batch: jnp.ndarray) -> jnp.ndarray:
  """Per-site condition numbers for D (uses symmetrized D)."""
  return _vcond(symmetrize_3x3(d_batch))
