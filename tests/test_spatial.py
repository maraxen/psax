"""Spatial coordinate and tensor transforms."""

import jax.numpy as jnp

from psax.spatial.coordinates import (
  cartesian_to_cylindrical,
  cartesian_to_spherical,
  cylindrical_to_cartesian,
  spherical_to_cartesian,
)
from psax.spatial.tensors import vector_to_cylindrical_frame


def test_roundtrip_cyl() -> None:
  x = jnp.array([[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]])
  c = cartesian_to_cylindrical(x)
  x2 = cylindrical_to_cartesian(c)
  assert jnp.allclose(x, x2)


def test_roundtrip_sph() -> None:
  x = jnp.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
  s = cartesian_to_spherical(x)
  x2 = spherical_to_cartesian(s)
  assert jnp.allclose(x, x2, atol=1e-5)


def test_vector_frame_norm() -> None:
  xyz = jnp.array([[1.0, 0.0, 0.0]])
  v = jnp.array([[0.0, 1.0, 0.0]])
  vp = vector_to_cylindrical_frame(xyz, v)
  assert jnp.allclose(jnp.linalg.norm(vp, axis=-1), jnp.linalg.norm(v, axis=-1))
