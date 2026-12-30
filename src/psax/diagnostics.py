"""Marks and warnings for results that are computed but may not mean what they seem to."""

from __future__ import annotations

import numpy as np

_RANK_TOLERANCE = 1e-6


class PSAWarning(UserWarning):
  """A result was computed but part of it needs a look."""


def rank_deficient_sites(
  x_ref: np.ndarray,
  edges_i: np.ndarray,
  edges_j: np.ndarray,
  edge_weights: np.ndarray,
) -> np.ndarray:
  """Sites whose reference neighbours do not determine F.

  F at a site is fixed by the weighted bond vectors to its neighbours only if they span three
  directions, that is if ``D = sum_j w_j dX_j dX_j^T`` has full rank. A site is marked when
  the smallest eigenvalue of ``D`` is at most ``1e-6`` times the largest, or when the site has
  no neighbour: fewer than three neighbours, or neighbours that are collinear or coplanar
  with it to within about one thousandth of their spread (a few thousandths of an Angstrom,
  the rounding of PDB coordinates). The mark is computed here in float64, on the host, so it
  does not depend on the precision JAX runs at. Runs outside ``jit``.

  Args:
    x_ref: Reference coordinates, ``(N, 3)`` or ``(B, N, 3)``.
    edges_i: Site each edge belongs to, ``(E,)``.
    edges_j: Neighbour of each edge, ``(E,)``.
    edge_weights: Weight of each edge, ``(E,)``.

  Returns:
    Boolean array, ``(N,)`` or ``(B, N)``.

  """
  x = np.asarray(x_ref, dtype=np.float64)
  i, j = np.asarray(edges_i), np.asarray(edges_j)
  w = np.asarray(edge_weights, dtype=np.float64)
  batched = x if x.ndim == 3 else x[None]
  bonds = batched[:, j] - batched[:, i]  # (B, E, 3)
  outer = w[:, None, None, None] * np.swapaxes(bonds[..., :, None] * bonds[..., None, :], 0, 1)
  d = np.zeros((batched.shape[1], batched.shape[0], 3, 3))
  np.add.at(d, i, outer)
  eigenvalues = np.linalg.eigvalsh(np.swapaxes(d, 0, 1))  # ascending, (B, N, 3)
  marked = eigenvalues[..., 0] <= _RANK_TOLERANCE * eigenvalues[..., 2]
  return marked if x.ndim == 3 else marked[0]
