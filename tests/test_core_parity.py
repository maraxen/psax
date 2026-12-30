"""Parity between JAX core and NumPy PSA reference."""

import jax.numpy as jnp
import numpy as np
import pytest

from psax.core.deformation import deformation_gradient_per_site
from psax.core.strain import green_lagrange_strain, principal_strain_eigenvalues
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.weights.pairwise import linear_decay_weights, linear_weights_two_structure_average

from reference_psa_numpy import deformation_gradient_dense_numpy, green_lagrange_numpy
from checks import assert_all, assert_close

pytestmark = pytest.mark.parity_numpy


@pytest.mark.parametrize("n", [4, 7])
def test_deformation_gradient_matches_numpy(numpy_rng: np.random.Generator, n: int) -> None:
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.03 + 0.01 * numpy_rng.standard_normal((n, 3))
  weights = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  weights = (weights + weights.T) / 2
  np.fill_diagonal(weights, 0.0)

  ei, ej, ew = edges_from_dense_weight_matrix(weights)
  f_jax = deformation_gradient_per_site(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    ei,
    ej,
    ew,
    ridge_eps=1e-12,
  )
  f_np = deformation_gradient_dense_numpy(weights, x_ref, x_def)
  assert_close(np.asarray(f_jax), f_np, rtol=1e-9, atol=1e-10)


def test_green_lagrange_matches_numpy_batch() -> None:
  n = 5
  f_np = np.random.default_rng(0).standard_normal((n, 3, 3))
  e_jax = green_lagrange_strain(jnp.asarray(f_np))
  e_np = np.stack([green_lagrange_numpy(f_np[i]) for i in range(n)])
  assert_close(np.asarray(e_jax), e_np, rtol=1e-6, atol=1e-7)


def test_linear_weights_average_matches_manual() -> None:
  x_ref = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
  x_def = x_ref * 1.01
  w_avg = linear_weights_two_structure_average(x_ref, x_def, 1.0, 2.0)
  w1 = linear_decay_weights(x_ref, 1.0, 2.0)
  w2 = linear_decay_weights(x_def, 1.0, 2.0)
  expected = (w1 + w2) / 2.0
  assert_close(w_avg, expected, rtol=1e-5, atol=1e-8)


def test_principal_strain_shape() -> None:
  f = jnp.eye(3) * 1.1
  e = green_lagrange_strain(f)
  lam = principal_strain_eigenvalues(e)
  assert lam.shape == (3,)
  assert_all(lam > 0)
