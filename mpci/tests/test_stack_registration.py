"""Tests for mpci.alignment.stack_registration."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.transform import EuclideanTransform

from mpci.alignment.stack_registration import (
    StackRegistrationError,
    overlap_mask,
    pair_planes_by_depth,
    register_stacks,
)

# the shift of the moving stack against the reference, in (row, column) pixels
SHIFT = (3, -5)


def shifted_stacks(noise: float, n_planes: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Make a reference stack of smoothed noise and a shifted, noisier copy of it.

    Parameters
    ----------
    noise : float
        The standard deviation of the noise added to the moving stack, relative to that of the
        reference stack.
    n_planes : int
        The number of planes of both stacks, each with a pattern of its own.

    Returns
    -------
    moving, reference : ndarray, shape (n_planes, 200, 200)
    """
    rng = np.random.default_rng(1)
    reference = np.stack(
        [gaussian_filter(rng.normal(size=(200, 200)), 2) for _ in range(n_planes)]
    )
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

    def test_register_stacks_on_planes_paired_by_depth(self):
        moving, reference = shifted_stacks(noise=0.5, n_planes=6)
        # the moving stack starts two planes deeper: its plane z shows reference plane z + 2
        moving = moving[2:]
        planes, ref_planes = pair_planes_by_depth(
            moving, 25.0 * np.arange(2, 6), reference, 25.0 * np.arange(6)
        )
        transform = register_stacks(planes, ref_planes)
        np.testing.assert_allclose(transform.translation, [-SHIFT[1], -SHIFT[0]], atol=0.5)

    def test_register_stacks_with_another_plane_count(self):
        moving, reference = shifted_stacks(noise=0.5)
        with self.assertRaisesRegex(StackRegistrationError, "3 and 2 planes"):
            register_stacks(moving, reference[:2])

    def test_register_stacks_without_keypoints(self):
        flat = np.zeros((3, 200, 200))
        with self.assertRaisesRegex(StackRegistrationError, "no keypoints"):
            register_stacks(flat, flat)

    def test_register_stacks_of_mismatched_planes(self):
        """Keypoints match between any two planes, but few of them agree on one transform."""
        moving, reference = shifted_stacks(noise=0.5, n_planes=4)
        # every plane is paired with the next one, which has a pattern of its own
        with self.assertRaisesRegex(StackRegistrationError, "inliers"):
            register_stacks(moving[:-1], reference[1:])


class TestOverlapMask(unittest.TestCase):
    def test_overlap_mask(self):
        # shifted right by 5 and up by 3 pixels, in (x, y)
        mask = overlap_mask((20, 30), EuclideanTransform(translation=(5, -3)))
        self.assertFalse(mask[:, :5].any())
        self.assertFalse(mask[17:].any())
        self.assertTrue(mask[:17, 5:].all())


class TestPairPlanesByDepth(unittest.TestCase):
    def setUp(self):
        # every plane holds its own index, the moving stack's offset by 10
        self.ref_stack = np.arange(4.0)[:, np.newaxis, np.newaxis] * np.ones((4, 2, 3))
        self.ref_depths = np.array([0.0, 25.0, 50.0, 75.0])
        self.stack = 10.0 + self.ref_stack

    def assert_pairs(self, depths, expected_planes, expected_ref_planes):
        planes, ref_planes = pair_planes_by_depth(
            self.stack, np.array(depths), self.ref_stack, self.ref_depths
        )
        np.testing.assert_allclose(planes[:, 0, 0], expected_planes)
        np.testing.assert_allclose(ref_planes[:, 0, 0], expected_ref_planes)
        self.assertEqual(planes.shape, ref_planes.shape)

    def test_pair_planes_by_depth(self):
        """Planes at the same depths are paired by index."""
        self.assert_pairs(self.ref_depths, [10, 11, 12, 13], [0, 1, 2, 3])

    def test_pair_planes_by_depth_between_planes(self):
        """A plane between two reference planes is paired with their weighted mean."""
        self.assert_pairs([5.0, 30.0, 60.0, 75.0], [10, 11, 12, 13], [0.2, 1.2, 2.4, 3])

    def test_pair_planes_by_depth_outside_the_reference_stack(self):
        """The planes above or below the reference stack are dropped."""
        self.assert_pairs([-25.0, 0.0, 25.0, 50.0], [11, 12, 13], [0, 1, 2])
        self.assert_pairs([50.0, 75.0, 100.0, 125.0], [10, 11], [2, 3])


if __name__ == "__main__":
    unittest.main()
