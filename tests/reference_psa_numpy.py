"""NumPy reference matching Sartori-Lab/PSA ``elastic.deformation_gradient`` (dense weights)."""

from __future__ import annotations

import numpy as np


def deformation_gradient_dense_numpy(
  weights: np.ndarray,
  x_ref: np.ndarray,
  x_def: np.ndarray,
) -> np.ndarray:
  """Per-site F with same double loop as PSA reference."""
  n = x_ref.shape[0]
  f = np.zeros((n, 3, 3), dtype=np.float64)
  for i in range(n):
    d_mat = np.zeros((3, 3), dtype=np.float64)
    a_mat = np.zeros((3, 3), dtype=np.float64)
    for j in range(n):
      if i != j and weights[i, j] > 0.0:
        d_x = x_ref[j] - x_ref[i]
        dx = x_def[j] - x_def[i]
        w_ij = weights[i, j]
        d_mat += w_ij * np.outer(d_x, d_x)
        a_mat += w_ij * np.outer(dx, d_x)
    f[i] = np.linalg.solve(d_mat.T, a_mat.T).T
  return f


def green_lagrange_numpy(f: np.ndarray) -> np.ndarray:
  """E = 0.5 (F^T F - I) for a single (3,3) or batched (N,3,3)."""
  if f.ndim == 2:
    c = f.T @ f
    return 0.5 * (c - np.eye(3))
  c = np.einsum("...ji,...jk->...ik", f, f)
  eye = np.eye(3)
  return 0.5 * (c - eye)
