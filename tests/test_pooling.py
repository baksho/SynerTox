import numpy as np
import pytest

from synertox.pooling import symmetric_pool


def test_swap_invariance_exact():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 768)), rng.normal(size=(5, 768))
    assert np.array_equal(symmetric_pool(a, b), symmetric_pool(b, a))


def test_output_dim_is_twice_input():
    a = np.ones((3, 768))
    assert symmetric_pool(a, a).shape == (3, 1536)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        symmetric_pool(np.ones((2, 4)), np.ones((2, 5)))
