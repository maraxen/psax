"""Map over leading axis with vmap or lax.map (from prxteinmpnn).

Vendored from prxteinmpnn/src/prxteinmpnn/utils/safe_map.py for standalone use.
``batch_size`` must be a Python int (static), not a JAX tracer, when used under ``jit``.

Original project: prxteinmpnn
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

import jax

if TYPE_CHECKING:
  from collections.abc import Callable

T = TypeVar("T")
U = TypeVar("U")


def safe_map(
  f: Callable[[T], U],
  xs: Any,  # noqa: ANN401
  batch_size: int | None = None,
) -> Any:  # noqa: ANN401
  """Map a function over the first axis of xs.

  Dispatches to jax.vmap if the input size is smaller than or equal to the batch size
  (or if batch_size is None). Otherwise uses jax.lax.map.

  Args:
      f: The function to map.
      xs: The input array(s) as a PyTree.
      batch_size: Chunk size for lax.map; None means vmap over the full leading axis.

  Returns:
      The result of mapping f over xs.

  """
  leaves = jax.tree_util.tree_leaves(xs)
  if not leaves:
    msg = "Input xs must not be an empty PyTree"
    raise ValueError(msg)

  num_elements = leaves[0].shape[0]

  if batch_size is None or num_elements <= batch_size:
    return jax.vmap(f)(xs)

  return jax.lax.map(f, xs, batch_size=batch_size)
