"""Batch / vmap interfaces for paired ref–def coordinates."""

import jax.numpy as jnp
import numpy as np
import pytest

from psax.batch.pairwise import (
  deformation_gradient_per_site_grid_ref_design,
  deformation_gradient_per_site_vmap_pairs,
)
from psax.core.deformation import deformation_gradient_per_site
from psax.graph.edges import edges_from_dense_weight_matrix
from checks import assert_close

pytestmark = pytest.mark.unit


def test_vmap_pairs_matches_loop(numpy_rng: np.random.Generator) -> None:
  b, n = 4, 6
  x_ref = numpy_rng.standard_normal((b, n, 3))
  x_def = x_ref * 1.02 + 0.01 * numpy_rng.standard_normal((b, n, 3))
  w = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  w = (w + w.T) / 2
  np.fill_diagonal(w, 0.0)
  ei, ej, ew = edges_from_dense_weight_matrix(w)

  f_vm = deformation_gradient_per_site_vmap_pairs(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    ei,
    ej,
    ew,
    edge_batch_mode="shared",
    ridge_eps=0.0,
  )
  f_loop = np.stack(
    [
      np.asarray(
        deformation_gradient_per_site(
          jnp.asarray(x_ref[i]),
          jnp.asarray(x_def[i]),
          ei,
          ej,
          ew,
          ridge_eps=0.0,
        ),
      )
      for i in range(b)
    ],
    axis=0,
  )
  assert_close(np.asarray(f_vm), f_loop, rtol=1e-10, atol=1e-10)


def test_grid_matches_nested_loops(numpy_rng: np.random.Generator) -> None:
  br, bd, n = 3, 2, 5
  x_ref = numpy_rng.standard_normal((br, n, 3))
  x_def = numpy_rng.standard_normal((bd, n, 3))
  w = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  w = (w + w.T) / 2
  np.fill_diagonal(w, 0.0)
  ei, ej, ew = edges_from_dense_weight_matrix(w)

  f_grid = deformation_gradient_per_site_grid_ref_design(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    ei,
    ej,
    ew,
    ridge_eps=0.0,
  )
  expected = np.zeros((br, bd, n, 3, 3))
  for ir in range(br):
    for jd in range(bd):
      expected[ir, jd] = np.asarray(
        deformation_gradient_per_site(
          jnp.asarray(x_ref[ir]),
          jnp.asarray(x_def[jd]),
          ei,
          ej,
          ew,
          ridge_eps=0.0,
        ),
      )
  assert_close(np.asarray(f_grid), expected, rtol=1e-10, atol=1e-10)


def test_run_pairwise_psa_batched_shared_graph(numpy_rng: np.random.Generator) -> None:
  from psax.run.pipeline import run_pairwise_psa_batched_shared_graph

  b, n = 3, 5
  x_ref = numpy_rng.standard_normal((b, n, 3))
  x_def = x_ref * 1.01 + 0.01 * numpy_rng.standard_normal((b, n, 3))
  w = numpy_rng.uniform(0.2, 1.0, size=(n, n))
  w = (w + w.T) / 2
  np.fill_diagonal(w, 0.0)

  out = run_pairwise_psa_batched_shared_graph(
    jnp.asarray(x_ref),
    jnp.asarray(x_def),
    weight_matrix=w,
  )
  assert out.deformation_gradient.shape == (b, n, 3, 3)
  assert out.green_lagrange_strain.shape == (b, n, 3, 3)
