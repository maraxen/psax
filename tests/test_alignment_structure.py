"""Kabsch alignment."""

import jax.numpy as jnp

from psax.alignment.structure import apply_rigid, kabsch_rmsd, kabsch_rotation_translation
from checks import assert_close


def test_kabsch_identity_rmsd() -> None:
  p = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
  q = p + 0.01
  rms = kabsch_rmsd(p, q)
  assert float(rms) < 0.02


def test_kabsch_rotation_recover() -> None:
  p = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
  angle = 0.3
  c, s = jnp.cos(angle), jnp.sin(angle)
  r_true = jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  q = apply_rigid(p, r_true, jnp.zeros(3))
  r_est, t = kabsch_rotation_translation(p, q)
  q_hat = apply_rigid(p, r_est, t)
  assert_close(q_hat, q, rtol=1e-5, atol=1e-5)
  assert float(kabsch_rmsd(p, q)) < 1e-5
