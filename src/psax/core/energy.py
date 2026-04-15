"""Saint Venant–Kirchhoff strain energy density (PSA ``elastic`` energy helpers)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import jit

# Default Lame parameters from PSA (Young 100 MPa, nu = 1/3) -> lambda, mu
DEFAULT_FIRST_LAME = 7.30e7
DEFAULT_SECOND_LAME = 3.76e7

KB = 1.380649e-23
AVOGADRO = 6.02214076e23


@jit
def saint_venant_kirchhoff_energy_density(
  lagrange_nonlinear: jnp.ndarray,
  first_lame: float = DEFAULT_FIRST_LAME,
  second_lame: float = DEFAULT_SECOND_LAME,
) -> jnp.ndarray:
  """psi = lambda/2 * tr(gam)^2 + mu * tr(gam^2) with gam = nonlinear Lagrange strain (3x3).

  For batched per-residue tensors, shape (..., 3, 3) -> psi shape (...).
  """
  tr_g = jnp.trace(lagrange_nonlinear, axis1=-1, axis2=-2)
  tr_g2 = jnp.trace(lagrange_nonlinear @ lagrange_nonlinear, axis1=-1, axis2=-2)
  return 0.5 * first_lame * tr_g**2 + second_lame * tr_g2


@jit
def integrate_energy_density(
  energy_density: jnp.ndarray,
  per_atom_volume: jnp.ndarray,
) -> jnp.ndarray:
  """Sum_i psi_i * V_i (same shape broadcast)."""
  return jnp.sum(energy_density * per_atom_volume)


def energy_to_units(energy_j: jnp.ndarray | float, units: str = "kT", temperature_k: float = 300.0) -> jnp.ndarray:
  """Convert integrated energy from Joules to kT, kJ/mol, kcal/mol."""
  e = jnp.asarray(energy_j)
  if units == "J":
    return e
  if units == "kT":
    kT = KB * temperature_k
    return e / kT
  if units == "kJ/mol":
    return e * AVOGADRO / 1e3
  if units == "kcal/mol":
    return e * AVOGADRO / 4.184e3
  msg = f"Unknown units {units!r}"
  raise ValueError(msg)
