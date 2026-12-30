"""Load structures via proxide (install proxide from source; not bundled with psax)."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp
import numpy as np

from psax.io.models import single_model_file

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
  chain_id: np.ndarray | None = None
  insertion_code: np.ndarray | None = None


def load_structure(
  path: str,
  *,
  selection: Literal["CA", "backbone"] = "CA",
  chains: list[int] | None = None,
  use_jax: bool = True,
  model: int = 0,
) -> PSAStructure:
  """Parse PDB/mmCIF with proxide and extract per-residue coordinates.

  Residues that lack a selected atom (CA, or any of N, CA, C, O for ``backbone``) are left
  out, so no coordinate is ever a placeholder. ``model`` is the position of the model in the
  file, counted from 0.

  Raises ImportError if proxide is not installed (install ``psax[io]``).
  """
  try:
    from proxide.io.parsing import parse_structure
  except ImportError as exc:
    msg = "proxide is required for psax.io.load_structure; pip install /path/to/proxide"
    raise ImportError(msg) from exc

  with single_model_file(path, model) as (model_path, model_in_file):
    protein = parse_structure(model_path, use_jax=use_jax)
  coords = protein.coordinates
  atom_mask = protein.atom_mask
  mask = protein.mask
  if coords.ndim == 4:  # several models stacked: keep one
    if model_in_file >= coords.shape[0]:
      msg = f"{path} has {coords.shape[0]} models; model {model} does not exist"
      raise ValueError(msg)
    coords = coords[model_in_file]
    atom_mask = None if atom_mask is None else atom_mask[model_in_file]
    mask = None if mask is None else mask[model_in_file]
  elif model_in_file:
    msg = f"{path} has one model; model {model} does not exist"
    raise ValueError(msg)

  if selection == "CA":
    needed = [ATOM37_CA]
    xyz = coords[:, ATOM37_CA, :]
  elif selection == "backbone":
    needed = [ATOM37_N, ATOM37_CA, ATOM37_C, ATOM37_O]
    xyz = jnp.mean(coords[:, jnp.array(needed), :], axis=1)
  else:
    msg = f"Unknown selection {selection!r}"
    raise ValueError(msg)

  if mask is None:
    mask = jnp.ones((xyz.shape[0],), dtype=jnp.float32)

  chain_index = protein.chain_index
  aatype = protein.aatype
  residue_index = protein.residue_index
  n = xyz.shape[0]
  chain_id = np.asarray(protein.chain_ids, dtype=str)[np.asarray(chain_index)]
  codes = protein.insertion_codes
  insertion_code = np.full(n, "") if codes is None else np.char.strip(np.asarray(codes, dtype=str))

  keep = np.ones(n, dtype=bool)
  if atom_mask is not None:
    keep = (np.asarray(atom_mask)[:, needed] > 0).all(axis=1)
  if chains is not None:
    keep &= np.isin(np.asarray(chain_index), np.asarray(chains))
  if not keep.all():
    xyz = xyz[keep]
    mask = mask[keep]
    chain_index = chain_index[keep]
    residue_index = residue_index[keep]
    aatype = aatype[keep]
    chain_id = chain_id[keep]
    insertion_code = insertion_code[keep]

  return PSAStructure(
    coordinates=xyz,
    aatype=aatype,
    residue_index=residue_index,
    chain_index=chain_index,
    mask=mask,
    chain_id=chain_id,
    insertion_code=insertion_code,
  )
