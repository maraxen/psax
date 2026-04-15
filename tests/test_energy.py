"""SVK energy density."""

import jax.numpy as jnp

from psax.core.energy import saint_venant_kirchhoff_energy_density
from psax.core.strain import green_lagrange_strain


def test_energy_density_positive() -> None:
  f = jnp.eye(3) * 1.01
  gam = green_lagrange_strain(f)
  psi = saint_venant_kirchhoff_energy_density(gam)
  assert float(psi) >= 0.0
