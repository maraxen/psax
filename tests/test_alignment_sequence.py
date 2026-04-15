"""Smoke tests for vendored soft Smith–Waterman."""

import jax.numpy as jnp

from psax.alignment.sequence import align_sequences


def test_align_sequences_two_proteins() -> None:
  # Two short sequences, padded with -1
  seq = jnp.array(
    [
      [0, 1, 2, 3, -1, -1],
      [0, 1, 2, 4, 5, -1],
    ],
  )
  m = align_sequences(seq, gap_open=-1.0, gap_extend=-0.1, temp=0.1)
  assert m.shape[0] == 1
  assert m.shape[-1] == 2
