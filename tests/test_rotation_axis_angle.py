"""Rotation axis and angle from the polar factor of the deformation gradient."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psax.core.strain import rotation_axis_angle_from_deformation_gradient as axis_angle

pytestmark = pytest.mark.unit

AXES = [
  (1.0, 0.0, 0.0),
  (0.0, 1.0, 0.0),
  (0.0, 0.0, 1.0),
  (1.0, 2.0, 3.0),
  (-0.3, 0.5, -0.8),
  (0.7, -0.6, 0.1),
]
ANGLES = [1e-6, 0.1, 1.0, np.pi / 2, 2.5, np.pi - 1e-6]
# Symmetric positive definite stretch, so that F = Q @ STRETCH has polar factor Q.
STRETCH = np.array([[1.4, 0.2, 0.1], [0.2, 0.9, -0.15], [0.1, -0.15, 1.1]])


def _unit(v) -> np.ndarray:
  v = np.asarray(v, dtype=np.float64)
  return v / np.linalg.norm(v)


def _rotation(n: np.ndarray, theta: float) -> np.ndarray:
  """Right-handed rotation by theta about the unit vector n (Rodrigues)."""
  k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
  return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _reflection(n: np.ndarray) -> np.ndarray:
  """Reflection through the plane normal to n."""
  return np.eye(3) - 2.0 * np.outer(n, n)


def _psa_expression(f: np.ndarray) -> tuple[np.ndarray, float]:
  """PSA ``elastic.rotations`` (commit a55f44ee) for a single deformation gradient."""
  w, _s, vt = np.linalg.svd(f)
  u = w @ vt  # orthogonal polar factor
  if np.linalg.det(u) > 0:
    axis = np.array([u[2, 1] - u[1, 2], u[2, 0] - u[0, 2], u[0, 1] - u[1, 0]])
    angle = np.arccos((np.trace(u) - 1) / 2.0)
  else:
    axis = -np.array([u[2, 1] - u[1, 2], u[2, 0] - u[0, 2], u[0, 1] - u[1, 0]])
    angle = np.arccos((np.trace(u) + 1) / 2.0)
  return axis / np.linalg.norm(axis), angle


@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.parametrize("raw_axis", AXES)
def test_proper_axis_and_angle(raw_axis, theta) -> None:
  n = _unit(raw_axis)
  r = _rotation(n, theta)
  axis, angle = axis_angle(jnp.asarray(r @ STRETCH))
  axis = np.asarray(axis)
  assert np.allclose(axis, n, rtol=0.0, atol=1e-8)
  assert np.allclose(r @ axis, axis, rtol=0.0, atol=1e-8)
  assert np.allclose(_rotation(axis, float(angle)), r, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.parametrize("raw_axis", AXES)
def test_improper_axis_and_angle(raw_axis, theta) -> None:
  n = _unit(raw_axis)
  s = _rotation(n, theta) @ _reflection(n)
  assert np.linalg.det(s) < 0
  axis, angle = axis_angle(jnp.asarray(s @ STRETCH))
  axis = np.asarray(axis)
  assert np.allclose(axis, n, rtol=0.0, atol=1e-8)
  assert np.allclose(s @ axis, -axis, rtol=0.0, atol=1e-8)
  rebuilt = _rotation(axis, float(angle)) @ _reflection(axis)
  assert np.allclose(rebuilt, s, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("f", [np.eye(3), STRETCH], ids=["identity", "pure_stretch"])
def test_no_rotation_gives_near_zero_axis_in_float64(f) -> None:
  axis, angle = axis_angle(jnp.asarray(f))
  assert float(jnp.linalg.norm(axis)) <= 1e-10
  assert float(angle) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
  ("q", "expected_angle"),
  [
    (_rotation(_unit((1.0, 2.0, 3.0)), np.pi), np.pi),
    (_reflection(_unit((1.0, 2.0, 3.0))), 0.0),
    (-np.eye(3), np.pi),
  ],
  ids=["half_turn", "pure_reflection", "inversion"],
)
def test_vanishing_skew_part_gives_near_zero_axis_in_float64(q, expected_angle) -> None:
  axis, angle = axis_angle(jnp.asarray(q @ STRETCH))
  assert float(jnp.linalg.norm(axis)) <= 1e-10
  assert float(angle) == pytest.approx(expected_angle, abs=1e-6)


def _mixed_batch() -> np.ndarray:
  rng = np.random.default_rng(3)
  f = np.eye(3) + 0.6 * rng.standard_normal((16, 3, 3))
  f[::2] *= np.sign(np.linalg.det(f[::2]))[:, None, None]
  f[1::2] *= -np.sign(np.linalg.det(f[1::2]))[:, None, None]
  return f


@pytest.mark.parametrize("convention", ["right_handed", "psa"])
def test_batched_equals_looped(convention) -> None:
  f = jnp.asarray(_mixed_batch())
  looped = [axis_angle(x, axis_convention=convention) for x in f]
  axes = np.stack([np.asarray(a) for a, _ in looped])
  angles = np.stack([np.asarray(t) for _, t in looped])
  vmapped = jax.vmap(lambda x: axis_angle(x, axis_convention=convention))(f)
  for axis_b, angle_b in (vmapped, axis_angle(f, axis_convention=convention)):
    assert np.allclose(np.asarray(axis_b), axes, rtol=0.0, atol=1e-12)
    assert np.allclose(np.asarray(angle_b), angles, rtol=0.0, atol=1e-12)


def test_psa_convention_matches_written_out_expression() -> None:
  for f in _mixed_batch():
    axis, angle = axis_angle(jnp.asarray(f), axis_convention="psa")
    expected_axis, expected_angle = _psa_expression(f)
    assert np.allclose(np.asarray(axis), expected_axis, rtol=0.0, atol=1e-10)
    assert float(angle) == pytest.approx(expected_angle, abs=1e-10)


def test_psa_convention_stored_example() -> None:
  """Rotation about (1, 2, 3) / sqrt(14); components are (x, -y, -z) of that axis."""
  r = _rotation(_unit((1.0, 2.0, 3.0)), 1.0)
  axis, _ = axis_angle(jnp.asarray(r), axis_convention="psa")
  assert np.allclose(np.asarray(axis), np.array([1.0, -2.0, -3.0]) / np.sqrt(14.0))


def test_unknown_convention_raises() -> None:
  with pytest.raises(ValueError, match="axis_convention"):
    axis_angle(jnp.eye(3), axis_convention="other")
