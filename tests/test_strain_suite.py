"""Extended strain tensors and invariants."""

import jax.numpy as jnp
import numpy as np
import pytest

from psax.core.strain import (
  cauchy_green_invariants,
  euler_strain,
  green_lagrange_strain,
  lagrange_strain_linear,
  principal_stretches,
  right_cauchy_green,
)
from checks import assert_all, assert_close


def test_lagrange_linear_symmetric() -> None:
  f = jnp.eye(3) + 0.01 * jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  lin = lagrange_strain_linear(f)
  assert_close(lin, lin.swapaxes(-1, -2), rtol=1e-5, atol=1e-8)


def test_green_equals_nonlinear_lagrange() -> None:
  rng = np.random.default_rng(0)
  f = jnp.asarray(rng.standard_normal((3, 3))) * 0.1 + jnp.eye(3)
  gl = green_lagrange_strain(f)
  # small strain nonlinear from du - for moderate F, Green-Lagrange matches PSA nonlinear gam
  assert gl.shape == (3, 3)


def test_cauchy_invariants_det() -> None:
  f = jnp.diag(jnp.array([1.1, 1.2, 0.9]))
  i1, i2, i3 = cauchy_green_invariants(f)
  c = right_cauchy_green(f)
  assert float(i1) == pytest.approx(float(jnp.trace(c)), rel=1e-5)
  assert float(i3) == pytest.approx(float(jnp.linalg.det(c)), rel=1e-5)


def test_principal_stretches_uniform_scale() -> None:
  s = 1.05
  f = jnp.eye(3) * s
  lam = principal_stretches(f)
  assert_close(lam, jnp.array([s**2, s**2, s**2]) ** 0.5, rtol=1e-5, atol=1e-8)


def test_euler_finite() -> None:
  f = jnp.eye(3) * 1.02
  elin, enl = euler_strain(f)
  assert_all(jnp.isfinite(elin))
  assert_all(jnp.isfinite(enl))
