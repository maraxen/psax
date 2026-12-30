"""Solver dispatch and conditioning."""

import jax.numpy as jnp
import numpy as np

from psax.core.deformation import deformation_gradient_per_site
from psax.core.solvers import symmetrize_3x3
from psax.graph.edges import edges_from_dense_weight_matrix
from checks import assert_all, assert_close


def test_symmetrize() -> None:
  a = jnp.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
  s = symmetrize_3x3(a)
  assert_close(s, s.swapaxes(-1, -2), rtol=1e-5, atol=1e-8)


def test_lstsq_no_nan_on_rank_deficient() -> None:
  rng = np.random.default_rng(1)
  n = 6
  x_ref = rng.standard_normal((n, 3)) * 0.01
  x_ref[:, 2] *= 0.001
  x_def = x_ref + 0.001 * rng.standard_normal((n, 3))
  w = rng.uniform(0.1, 1.0, (n, n))
  w = (w + w.T) / 2
  np.fill_diagonal(w, 0.0)
  ei, ej, ew = edges_from_dense_weight_matrix(w)
  f = deformation_gradient_per_site(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    ei,
    ej,
    ew,
    ridge_eps=1e-10,
    method="lstsq",
  )
  assert_all(jnp.isfinite(f))


def test_diagnostics_cond() -> None:
  rng = np.random.default_rng(2)
  n = 5
  x = rng.standard_normal((n, 3))
  w = np.ones((n, n)) - np.eye(n)
  ei, ej, ew = edges_from_dense_weight_matrix(w)
  out = deformation_gradient_per_site(
    jnp.asarray(x),
    jnp.asarray(x * 1.01),
    ei,
    ej,
    ew,
    return_diagnostics=True,
  )
  assert isinstance(out, tuple)
  f, diag = out
  assert "cond_D" in diag
  assert diag["cond_D"].shape == (n,)
  assert f.shape == (n, 3, 3)
