"""Cartesian / cylindrical / spherical transforms."""

from __future__ import annotations

import jax.numpy as jnp
from jax import jit


@jit
def cartesian_to_cylindrical(coordinates: jnp.ndarray) -> jnp.ndarray:
  """(x,y,z) -> (r, theta, z)."""
  x, y, z = coordinates[..., 0], coordinates[..., 1], coordinates[..., 2]
  r = jnp.sqrt(x**2 + y**2)
  theta = jnp.arctan2(y, x)
  return jnp.stack([r, theta, z], axis=-1)


@jit
def cylindrical_to_cartesian(cyl: jnp.ndarray) -> jnp.ndarray:
  """(r, theta, z) -> (x,y,z)."""
  r, theta, z = cyl[..., 0], cyl[..., 1], cyl[..., 2]
  x = r * jnp.cos(theta)
  y = r * jnp.sin(theta)
  return jnp.stack([x, y, z], axis=-1)


@jit
def cartesian_to_spherical(coordinates: jnp.ndarray) -> jnp.ndarray:
  """(x,y,z) -> (r, theta, phi) with theta azimuthal (xy), phi polar from +z."""
  x, y, z = coordinates[..., 0], coordinates[..., 1], coordinates[..., 2]
  r = jnp.sqrt(x**2 + y**2 + z**2)
  theta = jnp.arctan2(y, x)
  phi = jnp.arccos(jnp.clip(z / jnp.maximum(r, 1e-12), -1.0, 1.0))
  return jnp.stack([r, theta, phi], axis=-1)


@jit
def spherical_to_cartesian(sph: jnp.ndarray) -> jnp.ndarray:
  """(r, theta, phi) -> (x,y,z)."""
  r, theta, phi = sph[..., 0], sph[..., 1], sph[..., 2]
  sin_phi = jnp.sin(phi)
  x = r * sin_phi * jnp.cos(theta)
  y = r * sin_phi * jnp.sin(theta)
  z = r * jnp.cos(phi)
  return jnp.stack([x, y, z], axis=-1)
