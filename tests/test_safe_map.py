"""Vendored ``safe_map`` behavior."""

import jax
import jax.numpy as jnp

from psax.utils.safe_map import safe_map
from checks import assert_close


def test_safe_map_vmap_dispatch() -> None:
  def f(x: jnp.ndarray) -> jnp.ndarray:
    return x + 1

  xs = jnp.arange(10)
  res = safe_map(f, xs, batch_size=20)
  assert_close(res, xs + 1, rtol=1e-5, atol=1e-8)
  res = safe_map(f, xs, batch_size=10)
  assert_close(res, xs + 1, rtol=1e-5, atol=1e-8)
  res = safe_map(f, xs, batch_size=None)
  assert_close(res, xs + 1, rtol=1e-5, atol=1e-8)


def test_safe_map_lax_map_dispatch() -> None:
  def f(x: jnp.ndarray) -> jnp.ndarray:
    return x + 1

  xs = jnp.arange(10)
  res = safe_map(f, xs, batch_size=5)
  assert_close(res, xs + 1, rtol=1e-5, atol=1e-8)
  res = safe_map(f, xs, batch_size=1)
  assert_close(res, xs + 1, rtol=1e-5, atol=1e-8)


def test_safe_map_jit_compatibility() -> None:
  @jax.jit
  def run_safe_map(x: jnp.ndarray) -> jnp.ndarray:
    return safe_map(lambda v: v + 1, x, batch_size=20)

  x = jnp.arange(5)
  assert_close(run_safe_map(x), x + 1, rtol=1e-5, atol=1e-8)
