"""Synthetic geometries and elementary deformations (PSA ``forms.py`` style)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from psax.spatial.coordinates import cartesian_to_cylindrical, cylindrical_to_cartesian


def generate_rod(
  r0: float = 20.0,
  z0: float = 180.0,
  theta0: float = 6.283185307179586,
  ds: float = 4.0,
) -> jnp.ndarray:
  """Points on a cylindrical rod (PSA ``generate_rod``)."""
  n = int(z0 / ds)
  z = jnp.arange(n, dtype=jnp.float32) * ds
  theta = (z / z0) * theta0
  r = jnp.full_like(z, r0)
  cyl = jnp.stack([r, theta, z], axis=-1)
  return cylindrical_to_cartesian(cyl)


def twist_deform(xyz: jnp.ndarray, d: float = 0.01) -> jnp.ndarray:
  """Azimuthal shear: theta -> theta + d * z (PSA ``twist``)."""
  cyl = cartesian_to_cylindrical(xyz)
  r, theta, z = cyl[..., 0], cyl[..., 1], cyl[..., 2]
  theta_new = theta + d * z
  return cylindrical_to_cartesian(jnp.stack([r, theta_new, z], axis=-1))


def radial_extension(xyz: jnp.ndarray, d: float = 0.5) -> jnp.ndarray:
  """Scale cylindrical radius r -> r * (1 + d)."""
  cyl = cartesian_to_cylindrical(xyz)
  r, theta, z = cyl[..., 0], cyl[..., 1], cyl[..., 2]
  r_new = r * (1.0 + d)
  return cylindrical_to_cartesian(jnp.stack([r_new, theta, z], axis=-1))


def spin_deform(xyz: jnp.ndarray, d: float) -> jnp.ndarray:
  """Angular shear: theta -> theta + d * r (PSA ``spin``)."""
  cyl = cartesian_to_cylindrical(xyz)
  r, theta, z = cyl[..., 0], cyl[..., 1], cyl[..., 2]
  theta_new = theta + d * r
  return cylindrical_to_cartesian(jnp.stack([r, theta_new, z], axis=-1))


def gaussian_noise(xyz: jnp.ndarray, key: jax.Array, sigma: float) -> jnp.ndarray:
  return xyz + sigma * jax.random.normal(key, xyz.shape)
