"""Strain tensors, invariants, principal stretches, and rotation from deformation gradients."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit
from jax.scipy.linalg import polar as polar_decomp


@jit
def green_lagrange_strain(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """Green–Lagrange strain E = 0.5 (F^T F - I). Accepts (..., 3, 3)."""
  c = jnp.swapaxes(deformation_gradient, -1, -2) @ deformation_gradient
  id3 = jnp.eye(3, dtype=c.dtype)
  return 0.5 * (c - id3)


@jit
def lagrange_strain_linear(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """Small (engineering) strain from displacement gradient du = F - I: sym(du)/2."""
  id3 = jnp.eye(3, dtype=deformation_gradient.dtype)
  du = deformation_gradient - id3
  return 0.5 * (du + jnp.swapaxes(du, -1, -2))


@jit
def lagrange_strain_nonlinear(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """Nonlinear Lagrangian strain tensor (equals Green–Lagrange E)."""
  return green_lagrange_strain(deformation_gradient)


@jit
def euler_strain(deformation_gradient: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Euler (spatial) strain: linear and nonlinear, from F^{-1}.

  dU = I - F^{-1}; eps_lin = sym(dU)/2; eps_nl = sym(dU) - dU^T dU / 2 (matching PSA).
  """
  id3 = jnp.eye(3, dtype=deformation_gradient.dtype)
  finv = jnp.linalg.inv(deformation_gradient)
  du = id3 - finv
  eps_lin = 0.5 * (du + jnp.swapaxes(du, -1, -2))
  du_td = jnp.swapaxes(du, -1, -2) @ du
  eps_nl = 0.5 * (du + jnp.swapaxes(du, -1, -2) - du_td)
  return eps_lin, eps_nl


@jit
def right_cauchy_green(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """C = F^T F."""
  return jnp.swapaxes(deformation_gradient, -1, -2) @ deformation_gradient


@jit
def cauchy_green_invariants(deformation_gradient: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Scalar invariants I1, I2, I3 of C = F^T F (PSA ``invariants_from_g`` style on C).

  Uses C directly: I1 = tr(C), I3 = det(C),
  I2 = - (tr(C^2) - tr(C)^2) / 2 (algebraic invariant for 3x3).
  """
  c = right_cauchy_green(deformation_gradient)
  i1 = jnp.trace(c, axis1=-1, axis2=-2)
  tr_c2 = jnp.trace(c @ c, axis1=-1, axis2=-2)
  i2 = -0.5 * (tr_c2 - i1**2)
  i3 = jnp.linalg.det(c)
  return i1, i2, i3


@jit
def principal_stretch_squared(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """Eigenvalues of C = F^T F (ascending); stretches are ``sqrt`` of these."""
  c = right_cauchy_green(deformation_gradient)
  return jnp.linalg.eigvalsh(c)


@jit
def principal_stretches(deformation_gradient: jnp.ndarray) -> jnp.ndarray:
  """Principal stretch magnitudes ``lambda_i = sqrt(eig_i(C))``."""
  lam2 = principal_stretch_squared(deformation_gradient)
  return jnp.sqrt(jnp.maximum(lam2, 0.0))


@jit
def principal_strain_eigenvalues(green_lagrange_strain_tensor: jnp.ndarray) -> jnp.ndarray:
  """Eigenvalues of E (ascending order per ``eigvalsh``). Shape (..., 3)."""
  return jnp.linalg.eigvalsh(green_lagrange_strain_tensor)


def _fix_eigenvector_signs(vectors: jnp.ndarray) -> jnp.ndarray:
  """vectors (3, 3) columns = eigenvectors; flip so first significant entry is positive."""
  absv = jnp.abs(vectors)
  lead = jnp.argmax(absv > 1e-10, axis=0)
  pick = vectors[lead, jnp.arange(3)]
  flip = jnp.where(pick < 0, -1.0, 1.0)
  return vectors * flip


@jit
def principal_strain_eigensystem(green_lagrange_strain_tensor: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Eigendecomposition of E with deterministic eigenvector hemisphere (no RNG)."""
  evals, evecs = jnp.linalg.eigh(green_lagrange_strain_tensor)
  leading = green_lagrange_strain_tensor.shape[:-2]
  evecs_flat = evecs.reshape(-1, 3, 3)
  fixed_flat = jax.vmap(_fix_eigenvector_signs)(evecs_flat)
  fixed = fixed_flat.reshape(*leading, 3, 3)
  return evals, fixed


@partial(jit, static_argnames=("axis_convention",))
def rotation_axis_angle_from_deformation_gradient(
  deformation_gradient: jnp.ndarray,
  *,
  axis_convention: str = "right_handed",
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Rotation axis and angle of the orthogonal polar factor Q of F = Q P.

  Args:
    deformation_gradient: F, shape (..., 3, 3).
    axis_convention: ``"right_handed"`` (default) or ``"psa"``. ``"psa"`` uses the
      component order and sign of ``rotations`` in Sartori-Lab/PSA, which was also
      the only behaviour of psax up to 0.1.1.

  Returns:
    ``(axis, angle)`` with shapes (..., 3) and (...). The angle is in radians, in
    [0, pi]. The rotation matrix itself is not returned.

  With the default convention, n = ``axis`` and t = ``angle`` mean:

  * det(Q) > 0: Q is the right-handed rotation by t about n, so Q n = n.
  * det(Q) < 0: Q is the right-handed rotation by t about n combined with the
    reflection through the plane normal to n (the two commute), so Q n = -n.
    Here cos(t) = (tr(Q) + 1) / 2.

  In both cases the antisymmetric part of Q gives
  (Q21 - Q12, Q02 - Q20, Q10 - Q01) = 2 sin(t) n.

  With ``"psa"`` the vector is (Q21 - Q12, Q20 - Q02, Q01 - Q10), negated when
  det(Q) < 0, then normalized. The angle does not depend on the convention.

  Where sin(t) = 0 the antisymmetric part does not determine the axis: no rotation,
  a half turn, a pure reflection (t = 0 with det(Q) < 0) and inversion (t = pi with
  det(Q) < 0). The vector is normalized only if its norm exceeds 1e-10, and is
  otherwise returned as is (close to zero; PSA itself divides without this cutoff).
  Rounding in the polar decomposition can exceed the cutoff, in float32 in
  particular, and then the result is a unit vector whose direction carries no
  information. Near t = 0 and t = pi the axis error grows roughly as
  machine epsilon / sin(t), and the angle loses precision because it is computed
  with ``arccos``. Check the angle before using the axis.

  Raises:
    ValueError: if ``axis_convention`` is not one of the two names above.
  """
  if axis_convention not in ("right_handed", "psa"):
    msg = f"axis_convention must be 'right_handed' or 'psa', got {axis_convention!r}"
    raise ValueError(msg)
  # Right polar decomposition F = u @ p with u orthogonal.
  u, _p = polar_decomp(deformation_gradient, side="right")
  detu = jnp.linalg.det(u)
  # Rotation angle from trace
  tr = jnp.trace(u, axis1=-1, axis2=-2)
  cos_t = jnp.clip((tr - 1.0) / 2.0, -1.0, 1.0)
  cos_t_improper = jnp.clip((tr + 1.0) / 2.0, -1.0, 1.0)
  angle = jnp.where(detu > 0, jnp.arccos(cos_t), jnp.arccos(cos_t_improper))
  # Axis from the antisymmetric part of u.
  if axis_convention == "psa":
    skew = jnp.stack(
      [
        u[..., 2, 1] - u[..., 1, 2],
        u[..., 2, 0] - u[..., 0, 2],
        u[..., 0, 1] - u[..., 1, 0],
      ],
      axis=-1,
    )
    skew = jnp.where(detu[..., None] > 0, skew, -skew)
  else:
    skew = jnp.stack(
      [
        u[..., 2, 1] - u[..., 1, 2],
        u[..., 0, 2] - u[..., 2, 0],
        u[..., 1, 0] - u[..., 0, 1],
      ],
      axis=-1,
    )
  axis_norm = jnp.linalg.norm(skew, axis=-1, keepdims=True)
  axis = jnp.where(axis_norm > 1e-10, skew / jnp.maximum(axis_norm, 1e-10), skew)
  return axis, angle
