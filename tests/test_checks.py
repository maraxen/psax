"""The comparison helpers fail where numpy's own would pass."""

import numpy as np
import pytest

from checks import assert_all, assert_close

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
  ("actual", "desired"),
  [
    ([np.nan], [np.nan]),
    ([np.inf], [np.inf]),
    (np.empty(0), np.empty(0)),
    (np.empty((0, 3)), np.zeros(3)),
    (np.ones(3), 1.0),
    (np.ones((2, 3)), np.ones(3)),
    ([1.0], [1.1]),
    (np.array([], dtype=str), np.array([], dtype=str)),
  ],
)
def test_assert_close_fails(actual, desired) -> None:
  with pytest.raises(AssertionError):
    assert_close(actual, desired, atol=1e-9)


@pytest.mark.parametrize("condition", [np.empty(0, dtype=bool), [True, False], [1.0, 2.0]])
def test_assert_all_fails(condition) -> None:
  with pytest.raises(AssertionError):
    assert_all(condition)
