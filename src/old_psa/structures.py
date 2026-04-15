"""Minimal structure container for legacy PSA tests (replaces prxteinmpnn Protein)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class Protein(NamedTuple):
  """Subset of fields used by ``old_psa.psa.run_psa`` and its tests."""

  coordinates: jnp.ndarray
  aatype: jnp.ndarray
  one_hot_sequence: jnp.ndarray
  mask: jnp.ndarray
  residue_index: jnp.ndarray
  chain_index: jnp.ndarray
