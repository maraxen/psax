"""Load structures via proxide (install proxide from source; not bundled with psax)."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp

# Atom37 indices (AlphaFold / proxide chem.residues.atom_types)
ATOM37_CA = 1
ATOM37_N = 0
ATOM37_C = 2
ATOM37_O = 4


class PSAStructure(NamedTuple):
  """Aligned-ready structure arrays for PSA."""

  coordinates: jnp.ndarray
  aatype: jnp.ndarray
  residue_index: jnp.ndarray
  chain_index: jnp.ndarray
  mask: jnp.ndarray


def load_structure(
  path: str,
  *,
  selection: Literal["CA", "backbone"] = "CA",
  chains: list[int] | None = None,
  use_jax: bool = True,
) -> PSAStructure:
  """Parse PDB/mmCIF with proxide and extract per-residue coordinates.

  Raises ImportError if proxide is not installed (install ``psax[io]``).
  """
  try:
    from proxide.io.parsing import parse_structure
  except ImportError as exc:
    msg = "proxide is required for psax.io.load_structure; pip install /path/to/proxide"
    raise ImportError(msg) from exc

  protein = parse_structure(path, use_jax=use_jax)
  coords = protein.coordinates
  if selection == "CA":
    xyz = coords[:, ATOM37_CA, :]
  elif selection == "backbone":
    # mean of N, CA, C, O when present
    idx = jnp.array([ATOM37_N, ATOM37_CA, ATOM37_C, ATOM37_O])
    m = protein.atom_mask[:, idx] if protein.atom_mask is not None else jnp.ones((coords.shape[0], 4))
    bb = coords[:, idx, :]
    xyz = jnp.sum(bb * m[..., None], axis=1) / jnp.maximum(jnp.sum(m, axis=1, keepdims=True), 1e-6)
  else:
    msg = f"Unknown selection {selection!r}"
    raise ValueError(msg)

  mask = protein.mask
  if mask is None:
    mask = jnp.ones((xyz.shape[0],), dtype=jnp.float32)

  chain_index = protein.chain_index
  aatype = protein.aatype
  residue_index = protein.residue_index
  if chains is not None:
    keep = jnp.isin(chain_index, jnp.array(chains))
    xyz = xyz[keep]
    mask = mask[keep]
    chain_index = chain_index[keep]
    residue_index = residue_index[keep]
    aatype = aatype[keep]

  return PSAStructure(
    coordinates=xyz,
    aatype=aatype,
    residue_index=residue_index,
    chain_index=chain_index,
    mask=mask,
  )
