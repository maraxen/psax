"""Parity vs Sartori-Lab/PSA ``elastic.deformation_gradient`` (dense weights, fp64)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from checks import assert_close
from psax.core.deformation import deformation_gradient_per_site
from psax.core.strain import green_lagrange_strain
from psax.graph.edges import edges_from_dense_weight_matrix

pytest.importorskip("psa")
from psa import elastic as psa_elastic  # noqa: E402


pytestmark = [pytest.mark.parity_upstream, pytest.mark.unit]


@pytest.mark.parametrize("n", [4, 7])
def test_deformation_gradient_matches_upstream_dense(
  numpy_rng: np.random.Generator,
  n: int,
) -> None:
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.03 + 0.01 * numpy_rng.standard_normal((n, 3))
  weights = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  weights = (weights + weights.T) / 2
  np.fill_diagonal(weights, 0.0)

  f_psa = psa_elastic.deformation_gradient(weights, x_ref, x_def)
  ei, ej, ew = edges_from_dense_weight_matrix(weights)
  f_jax = deformation_gradient_per_site(
    jnp.asarray(x_ref, dtype=jnp.float64),
    jnp.asarray(x_def, dtype=jnp.float64),
    ei,
    ej,
    ew,
    ridge_eps=0.0,
  )
  assert_close(f_psa, np.asarray(f_jax), rtol=1e-12, atol=1e-12)


def test_green_lagrange_from_upstream_f_matches_psax(numpy_rng: np.random.Generator) -> None:
  n = 6
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.01 + 0.02 * numpy_rng.standard_normal((n, 3))
  weights = numpy_rng.uniform(0.3, 1.0, size=(n, n))
  weights = (weights + weights.T) / 2
  np.fill_diagonal(weights, 0.0)

  f_psa = psa_elastic.deformation_gradient(weights, x_ref, x_def)
  e_psax = green_lagrange_strain(jnp.asarray(f_psa, dtype=jnp.float64))
  for i in range(n):
    c = f_psa[i].T @ f_psa[i]
    e_np = 0.5 * (c - np.eye(3))
    assert_close(np.asarray(e_psax[i]), e_np, rtol=1e-11, atol=1e-12)
