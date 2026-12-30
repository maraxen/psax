"""Comparisons that cannot pass on NaN, on an empty array or on a broadcast shape."""

from __future__ import annotations

import numpy as np


def assert_all(condition, err_msg: str = "") -> None:
  """A boolean array with at least one element, every one of them true."""
  c = np.asarray(condition)
  assert c.dtype == bool, f"not a boolean array: {c.dtype} {err_msg}"
  assert c.size, f"nothing to check {err_msg}"
  assert c.all(), f"false for {int((~c).sum())} of {c.size} {err_msg}"


def assert_close(actual, desired, *, atol: float = 0.0, rtol: float = 0.0, err_msg: str = "") -> None:
  """Equal shape, at least one element, all finite, and equal within ``atol + rtol * |desired|``.

  With both tolerances zero (the default) the values must be equal; this is also the form for
  integers, booleans and strings.
  """
  a, d = np.asarray(actual), np.asarray(desired)
  assert a.shape == d.shape, f"shape {a.shape} is not {d.shape} {err_msg}"
  assert a.size, f"nothing to compare {err_msg}"
  if a.dtype.kind in "fc" or d.dtype.kind in "fc":
    assert np.isfinite(a).all() and np.isfinite(d).all(), f"a value is not finite {err_msg}"
    np.testing.assert_allclose(a, d, atol=atol, rtol=rtol, err_msg=err_msg)
  else:
    np.testing.assert_array_equal(a, d, err_msg=err_msg)
