"""Order-invariant pooling of a drug pair.

For per-drug vectors h_a, h_b the pair representation is [h_a + h_b ; h_a * h_b].
Both terms are symmetric in (a, b), so swapping the drugs cannot change the output.
"""
import numpy as np


def symmetric_pool(h_a: np.ndarray, h_b: np.ndarray) -> np.ndarray:
    """Return concat([h_a + h_b, h_a * h_b]) along the last axis."""
    h_a = np.asarray(h_a)
    h_b = np.asarray(h_b)
    if h_a.shape != h_b.shape:
        raise ValueError(f"shape mismatch: {h_a.shape} vs {h_b.shape}")
    return np.concatenate([h_a + h_b, h_a * h_b], axis=-1)
