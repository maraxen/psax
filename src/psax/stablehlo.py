"""Export PSA kernels to StableHLO via :mod:`jax.export` (serialized VHLO / JAX calling convention).

Method reference: Sartori & Leibler, *Phys. Rev. X* **14**, 011042 (2024),
https://doi.org/10.1103/PhysRevX.14.011042 — implementation lineage:
https://github.com/Sartori-Lab/PSA

Artifacts are **JAX-version-specific** (serialization format and calling-convention version).
Reload and run with the same JAX minor you used to export, or consult JAX export docs for
compatibility expectations.

The high-level PSA pipeline :func:`psax.run.pipeline.run_pairwise_psa` is **not** exported here:
it builds weights with NumPy outside of ``jit``. Export assumes you provide coordinates and a
directed edge list (``edges_i``, ``edges_j``, ``edge_weights``) with fixed static shapes
``(N, 3)`` and ``(E,)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
from jax import export

from psax.core.deformation import deformation_gradient_per_site
from psax.core.strain import green_lagrange_strain, principal_strain_eigenvalues

SolverMethod = Literal["solve", "lstsq", "svd"]


def _dtype_from_label(label: str) -> jnp.dtype:
  s = label.lower().replace("float", "f")
  if s in ("f32", "float32"):
    return jnp.dtype(jnp.float32)
  if s in ("f64", "float64"):
    return jnp.dtype(jnp.float64)
  msg = f"unsupported dtype label {label!r}; use f32 or f64"
  raise ValueError(msg)


def _normalize_dtype(dtype: jnp.dtype | str | type) -> jnp.dtype:
  if isinstance(dtype, str):
    return _dtype_from_label(dtype)
  # jnp.float64, jnp.float32, or numpy scalar types
  return jnp.dtype(dtype)


def export_deformation_gradient(
  n_sites: int,
  n_edges: int,
  *,
  method: SolverMethod = "solve",
  ridge_eps: float = 0.0,
  rcond: float | None = None,
  dtype: jnp.dtype | str | type = jnp.float64,
  platforms: tuple[str, ...] = ("cpu",),
) -> export.Exported:
  """Export :func:`~psax.core.deformation.deformation_gradient_per_site` at fixed shapes.

  ``method``, ``ridge_eps``, and ``rcond`` are fixed at export time (new values require a new export).

  Args:
      n_sites: ``N`` (number of sites); coordinates are ``(N, 3)``.
      n_edges: ``E`` (number of directed edges).
      dtype: Floating dtype for coordinates and edge weights (``f32`` / ``f64`` or ``jnp.float32`` / ``jnp.float64``).
      platforms: JAX export platforms tuple, e.g. ``("cpu",)`` or ``("cuda",)``.
  """
  dt = _normalize_dtype(dtype)

  @jax.jit
  def forward(
    x_ref: jnp.ndarray,
    x_def: jnp.ndarray,
    edges_i: jnp.ndarray,
    edges_j: jnp.ndarray,
    edge_weights: jnp.ndarray,
  ) -> jnp.ndarray:
    return deformation_gradient_per_site(
      x_ref,
      x_def,
      edges_i,
      edges_j,
      edge_weights,
      ridge_eps=ridge_eps,
      method=method,
      rcond=rcond,
    )

  specs = (
    jax.ShapeDtypeStruct((n_sites, 3), dt),
    jax.ShapeDtypeStruct((n_sites, 3), dt),
    jax.ShapeDtypeStruct((n_edges,), jnp.int32),
    jax.ShapeDtypeStruct((n_edges,), jnp.int32),
    jax.ShapeDtypeStruct((n_edges,), dt),
  )
  return export.export(forward, platforms=platforms)(*specs)


def export_strain_pipeline(
  n_sites: int,
  n_edges: int,
  *,
  method: SolverMethod = "solve",
  ridge_eps: float = 0.0,
  rcond: float | None = None,
  dtype: jnp.dtype | str | type = jnp.float64,
  platforms: tuple[str, ...] = ("cpu",),
) -> export.Exported:
  """Export ``F``, Green–Lagrange ``E``, and principal strain eigenvalues of ``E`` (ascending).

  Returns a single exported callable with the same inputs as :func:`export_deformation_gradient`
  and outputs ``(F, E, principal_eigenvalues)``.
  """
  dt = _normalize_dtype(dtype)

  @jax.jit
  def forward(
    x_ref: jnp.ndarray,
    x_def: jnp.ndarray,
    edges_i: jnp.ndarray,
    edges_j: jnp.ndarray,
    edge_weights: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    f = deformation_gradient_per_site(
      x_ref,
      x_def,
      edges_i,
      edges_j,
      edge_weights,
      ridge_eps=ridge_eps,
      method=method,
      rcond=rcond,
    )
    e_gl = green_lagrange_strain(f)
    lam = principal_strain_eigenvalues(e_gl)
    return f, e_gl, lam

  specs = (
    jax.ShapeDtypeStruct((n_sites, 3), dt),
    jax.ShapeDtypeStruct((n_sites, 3), dt),
    jax.ShapeDtypeStruct((n_edges,), jnp.int32),
    jax.ShapeDtypeStruct((n_edges,), jnp.int32),
    jax.ShapeDtypeStruct((n_edges,), dt),
  )
  return export.export(forward, platforms=platforms)(*specs)


def save_exported(exp: export.Exported, path: str | Path) -> None:
  """Serialize an :class:`jax.export.Exported` object to disk (requires ``flatbuffers``)."""
  Path(path).write_bytes(exp.serialize())


def load_exported(path: str | Path) -> export.Exported:
  """Load an object previously written by :func:`save_exported`."""
  return export.deserialize(Path(path).read_bytes())
