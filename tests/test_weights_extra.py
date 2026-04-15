"""Extra weight-matrix helpers."""

import numpy as np

from psax.weights.pairwise import minimal_knn_weights


def test_minimal_knn_weights_rows() -> None:
  xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
  w = minimal_knn_weights(xyz, k=2)
  assert w.shape == (4, 4)
  assert w[0].sum() == 2.0
  assert w[0, 1] == 1.0 and w[0, 2] == 1.0
