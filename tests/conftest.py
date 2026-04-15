"""Shared fixtures."""

import jax

# Match NumPy PSA reference and avoid unnecessary precision loss in tests.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from old_psa.structures import Protein


@pytest.fixture
def synthetic_protein_coordinates() -> jnp.ndarray:
  """Eight points with 3D spread so the global Gram matrix is well-conditioned."""
  n = 8
  t = jnp.arange(n, dtype=jnp.float64)
  return jnp.stack(
    [t * 3.8, 0.15 * jnp.sin(0.7 * t), 0.12 * jnp.cos(0.4 * t)],
    axis=-1,
  )


@pytest.fixture
def synthetic_protein(synthetic_protein_coordinates: jnp.ndarray) -> Protein:
  n = synthetic_protein_coordinates.shape[0]
  aatype = jnp.zeros((n,), dtype=jnp.int32)
  mask = jnp.ones((n,), dtype=jnp.float32)
  residue_index = jnp.arange(n, dtype=jnp.int32)
  chain_index = jnp.zeros((n,), dtype=jnp.int32)
  oh = jnp.eye(21)[aatype]
  return Protein(
    coordinates=synthetic_protein_coordinates,
    aatype=aatype,
    one_hot_sequence=oh,
    mask=mask,
    residue_index=residue_index,
    chain_index=chain_index,
  )


@pytest.fixture
def numpy_rng() -> np.random.Generator:
  return np.random.default_rng(42)
