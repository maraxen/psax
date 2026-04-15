"""Rotate tensors/vectors into local cylindrical frames (PSA-style)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import jit

from psax.spatial.coordinates import cartesian_to_cylindrical


def _rotation_cylindrical_to_cartesian(theta: jnp.ndarray) -> jnp.ndarray:
  """R such that v_cart = R @ v_cyl for (v_r, v_theta, v_z)."""
  c = jnp.cos(theta)
  s = jnp.sin(theta)
  row0 = jnp.stack([c, -s, jnp.zeros_like(theta)], axis=-1)
  row1 = jnp.stack([s, c, jnp.zeros_like(theta)], axis=-1)
  row2 = jnp.stack(
    [jnp.zeros_like(theta), jnp.zeros_like(theta), jnp.ones_like(theta)],
    axis=-1,
  )
  return jnp.stack([row0, row1, row2], axis=-2)


@jit
def vector_to_cylindrical_frame(cartesian_xyz: jnp.ndarray, vectors: jnp.ndarray) -> jnp.ndarray:
  """Express Cartesian vectors in cylindrical basis at each point (..., 3)."""
  cyl = cartesian_to_cylindrical(cartesian_xyz)
  theta = cyl[..., 1]
  r = _rotation_cylindrical_to_cartesian(theta)
  # v_cyl = R.T @ v_cart for columns: rows r @ v
  return jnp.einsum("...ki,...k->...i", r, vectors)


@jit
def tensor_to_cylindrical_frame(cartesian_xyz: jnp.ndarray, tensor: jnp.ndarray) -> jnp.ndarray:
  """Rotate 3x3 tensor T to cylindrical frame: R^T T R."""
  cyl = cartesian_to_cylindrical(cartesian_xyz)
  theta = cyl[..., 1]
  r = _rotation_cylindrical_to_cartesian(theta)
  return jnp.einsum("...ki,...kl,...lj->...ij", r, tensor, r)


# Aliases matching PSA naming
tensor_to_polar = tensor_to_cylindrical_frame
vector_to_polar = vector_to_cylindrical_frame
