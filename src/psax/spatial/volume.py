"""Effective per-atom volumes (simplified van der Waals overlap model, PSA-style)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

# Approximate VdW radii (Angstrom) by MPNN-style aa index 0-19 (+ unknown)
_VDW_RADII_AA = np.array(
  [
    2.0,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.275,
    2.0,
  ],
  dtype=np.float64,
)


def effective_atom_volumes(
  aatype: np.ndarray,
  total_protein_volume: float,
  *,
  scale: float = 1.0,
) -> np.ndarray:
  """Per-residue effective volume proportional to VdW sphere volume (rough PSA analogue).

  Args:
      aatype: (N,) int residue types 0-20.
      total_protein_volume: scalar sum target (same units as PSA workflow).
      scale: global multiplier.

  Returns:
      (N,) volumes summing approximately to ``total_protein_volume``.
  """
  aatype = np.asarray(aatype, dtype=np.int64)
  radii = _VDW_RADII_AA[np.clip(aatype, 0, 20)]
  vol_sphere = (4.0 / 3.0) * np.pi * radii**3
  raw = vol_sphere * scale
  return raw / np.sum(raw) * total_protein_volume
