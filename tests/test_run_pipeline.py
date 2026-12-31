"""Programmatic pipeline (no proxide)."""

import jax.numpy as jnp
import numpy as np
import pytest

from psax.run.pipeline import run_pairwise_psa

pytestmark = pytest.mark.unit


def test_run_pairwise_psa_synthetic(numpy_rng: np.random.Generator) -> None:
  n = 5
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.02 + 0.01 * numpy_rng.standard_normal((n, 3))
  out = run_pairwise_psa(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    weights="linear",
    r_inner=2.0,
    r_outer=5.0,
  )
  assert out.deformation_gradient.shape == (n, 3, 3)
  assert out.green_lagrange_strain.shape == (n, 3, 3)
  assert out.principal_strain_eigenvalues.shape == (n, 3)


def test_pairwise_result_npz_dict_roundtrip(numpy_rng: np.random.Generator) -> None:
  n = 3
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.01
  w = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  w = (w + w.T) / 2
  np.fill_diagonal(w, 0.0)
  out = run_pairwise_psa(jnp.asarray(x_ref), jnp.asarray(x_def), weight_matrix=w)
  d = out.as_numpy_dict()
  assert set(d.keys()) >= {
    "x_ref",
    "x_def",
    "deformation_gradient",
    "green_lagrange_strain",
    "principal_strain_eigenvalues",
  }
