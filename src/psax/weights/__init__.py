"""Neighborhood weight construction (PSA-compatible).

TODO(weights): extend with full parity for ``minimal`` kNN and fast sparse dict paths
from Sartori-Lab/PSA ``elastic.py`` where needed for large systems.
"""

from psax.weights.pairwise import (
  binary_radius_weights,
  intersect_binary_weights,
  linear_decay_weights,
  linear_weights_two_structure_average,
  minimal_knn_weights,
  union_binary_weights,
)

__all__ = [
  "binary_radius_weights",
  "intersect_binary_weights",
  "linear_decay_weights",
  "linear_weights_two_structure_average",
  "minimal_knn_weights",
  "union_binary_weights",
]
