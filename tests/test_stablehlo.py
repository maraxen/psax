"""jax.export / StableHLO roundtrip for PSA kernels."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from psax.core.deformation import deformation_gradient_per_site
from psax.core.strain import green_lagrange_strain, principal_strain_eigenvalues
from psax.graph.edges import edges_from_dense_weight_matrix
from psax.stablehlo import (
  export_deformation_gradient,
  export_strain_pipeline,
  load_exported,
  save_exported,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def tiny_graph(numpy_rng: np.random.Generator):
  n = 5
  x_ref = numpy_rng.standard_normal((n, 3))
  x_def = x_ref * 1.03 + 0.01 * numpy_rng.standard_normal((n, 3))
  weights = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  weights = (weights + weights.T) / 2
  np.fill_diagonal(weights, 0.0)
  ei, ej, ew = edges_from_dense_weight_matrix(weights)
  return (
    jnp.asarray(x_ref, dtype=jnp.float64),
    jnp.asarray(x_def, dtype=jnp.float64),
    ei,
    ej,
    jnp.asarray(ew, dtype=jnp.float64),
    int(ei.shape[0]),
  )


@pytest.mark.parametrize("method", ["solve", "lstsq", "svd"])
def test_export_strain_pipeline_roundtrip(method: str, tiny_graph, tmp_path) -> None:
  x_ref, x_def, ei, ej, ew, e_count = tiny_graph
  n_sites = int(x_ref.shape[0])
  exp = export_strain_pipeline(
    n_sites,
    e_count,
    method=method,  # type: ignore[arg-type]
    ridge_eps=1e-12,
    dtype=jnp.float64,
  )
  f_e, e_e, lam_e = exp.call(x_ref, x_def, ei, ej, ew)

  f = deformation_gradient_per_site(
    x_ref, x_def, ei, ej, ew, ridge_eps=1e-12, method=method
  )
  e_gl = green_lagrange_strain(f)
  lam = principal_strain_eigenvalues(e_gl)

  assert np.allclose(np.asarray(f_e), np.asarray(f), rtol=1e-9, atol=1e-10)
  assert np.allclose(np.asarray(e_e), np.asarray(e_gl), rtol=1e-9, atol=1e-10)
  assert np.allclose(np.asarray(lam_e), np.asarray(lam), rtol=1e-9, atol=1e-10)

  out = tmp_path / "exp.bin"
  save_exported(exp, out)
  exp2 = load_exported(out)
  f2, e2, lam2 = exp2.call(x_ref, x_def, ei, ej, ew)
  assert np.allclose(np.asarray(f2), np.asarray(f), rtol=1e-9, atol=1e-10)
  assert np.allclose(np.asarray(e2), np.asarray(e_gl), rtol=1e-9, atol=1e-10)
  assert np.allclose(np.asarray(lam2), np.asarray(lam), rtol=1e-9, atol=1e-10)


def test_export_deformation_gradient_matches_tiny(tiny_graph) -> None:
  x_ref, x_def, ei, ej, ew, e_count = tiny_graph
  n_sites = int(x_ref.shape[0])
  exp = export_deformation_gradient(n_sites, e_count, ridge_eps=1e-12, dtype=jnp.float64)
  f_e = exp.call(x_ref, x_def, ei, ej, ew)
  f = deformation_gradient_per_site(x_ref, x_def, ei, ej, ew, ridge_eps=1e-12)
  assert np.allclose(np.asarray(f_e), np.asarray(f), rtol=1e-9, atol=1e-10)


def test_export_f32_reasonable(tiny_graph) -> None:
  x_ref, x_def, ei, ej, ew, e_count = tiny_graph
  n_sites = int(x_ref.shape[0])
  x_ref = x_ref.astype(jnp.float32)
  x_def = x_def.astype(jnp.float32)
  ew = ew.astype(jnp.float32)
  exp = export_strain_pipeline(n_sites, e_count, ridge_eps=1e-6, dtype=jnp.float32)
  f_e, _, _ = exp.call(x_ref, x_def, ei, ej, ew)
  f = deformation_gradient_per_site(
    x_ref, x_def, ei, ej, ew, ridge_eps=1e-6, method="solve"
  )
  assert np.allclose(np.asarray(f_e), np.asarray(f), rtol=1e-5, atol=1e-5)
