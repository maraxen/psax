"""Synthetic deformation smoke tests."""

import jax.numpy as jnp

from psax.testing.forms import generate_rod, radial_extension, twist_deform
from checks import assert_all


def test_rod_finite() -> None:
  xyz = generate_rod(z0=40.0, ds=4.0)
  assert xyz.ndim == 2 and xyz.shape[1] == 3
  assert_all(jnp.isfinite(xyz))


def test_twist_small() -> None:
  xyz = generate_rod(z0=20.0, ds=2.0)
  y = twist_deform(xyz, d=0.001)
  assert_all(jnp.isfinite(y))


def test_radial() -> None:
  xyz = generate_rod(z0=16.0, ds=2.0)
  y = radial_extension(xyz, d=0.01)
  assert y.shape == xyz.shape
