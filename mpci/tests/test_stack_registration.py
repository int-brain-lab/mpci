"""Tests for mpci.alignment.stack_registration."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from mpci.alignment.stack_registration import register_stacks

# the shift of the moving stack against the reference, in (row, column) pixels
SHIFT = (3, -5)


def shifted_stacks(noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Make a reference stack of smoothed noise and a shifted, noisier copy of it.

    Parameters
    ----------
    noise : float
        The standard deviation of the noise added to the moving stack, relative to that of the
        reference stack.

    Returns
    -------
    moving, reference : ndarray, shape (3, 200, 200)
    """
    rng = np.random.default_rng(1)
    reference = np.stack([gaussian_filter(rng.normal(size=(200, 200)), 2) for _ in range(3)])
    moving = np.stack([shift(plane, SHIFT, order=1) for plane in reference])
    moving += noise * reference.std() * rng.normal(size=moving.shape)
    return moving, reference


class TestRegisterStacks(unittest.TestCase):
    def test_register_stacks(self):
        moving, reference = shifted_stacks(noise=0.5)
        transform = register_stacks(moving, reference)
        # the transform maps the moving stack onto the reference, in (x, y)
        np.testing.assert_allclose(transform.translation, [-SHIFT[1], -SHIFT[0]], atol=0.5)
        np.testing.assert_allclose(transform.rotation, 0, atol=0.01)

    def test_register_stacks_is_reproducible(self):
        # with this much noise an unseeded RANSAC fits a different transform on each call
        moving, reference = shifted_stacks(noise=0.5)
        first, second = (register_stacks(moving, reference).params for _ in range(2))
        np.testing.assert_array_equal(first, second)
