"""Tests for mpci.alignment.brain_surface."""

import unittest

import numpy as np

# the optional mpci[alignment] extra: without it, these tests are skipped
try:
    import plane2brain  # noqa: F401
except ImportError:
    raise unittest.SkipTest("needs the optional mpci[alignment] extra")

from mpci.alignment.brain_surface import (
    check_stack_planes,
    get_brain_surface_normal,
    get_surface_z,
    stack_plane_zs,
)
from mpci.loaders.local import BrainSurfacePoints


def stack_meta(zs, channels=2) -> dict:
    """Build the parts of a reference stack's metadata that its planes' depths are read from.

    Parameters
    ----------
    zs : float or list of float
        The metadata's z positions; a stack of one plane has a scalar.
    channels : int or list of int
        The saved channels; the rig saves channel 2 alone.

    Returns
    -------
    dict
        The metadata.
    """
    return {"scanImageParams": {"hStackManager": {"zs": zs}}, "channelSaved": channels}


class _ImageToMicrons:
    """Stand-in for the reference image's coordinate systems: relative coords -> µm."""

    def transform(self, points, source, target):
        return np.asarray(points) * 1000.0


class TestCorticalDepth(unittest.TestCase):
    def setUp(self):
        # three points on two planes, so the fitted surface is tilted
        self.points = [
            {"coords": [0.1, 0.1], "stack_idx": 0},
            {"coords": [0.1, 0.9], "stack_idx": 0},
            {"coords": [0.9, 0.5], "stack_idx": 1},
        ]
        self.meta = stack_meta([-300.0, -275.0, -250.0])

    def fit(self, cortical_depth=0.0, points=None):
        record = BrainSurfacePoints(
            points=points or self.points, cortical_depth=cortical_depth, source="file"
        )
        return get_brain_surface_normal(record, self.meta, _ImageToMicrons())

    def test_cortical_depth_moves_the_surface_up(self):
        """The points lie `cortical_depth` below the surface: the plane moves up, not tilts."""
        p0, n0, dv0 = self.fit()
        p1, n1, dv1 = self.fit(cortical_depth=100)
        self.assertAlmostEqual(dv1 - dv0, 100.0)
        np.testing.assert_allclose(p1 - p0, [0.0, 0.0, 100.0], atol=1e-9)
        np.testing.assert_allclose(n1, n0)

    def test_without_cortical_depth_the_points_are_the_surface(self):
        """Without a depth, dv_avg is the mean dv (negated z) of the points' planes."""
        _, _, dv = self.fit()
        self.assertAlmostEqual(dv, np.mean([300.0, 300.0, 275.0]))

    def test_surface_z(self):
        """The surface z is the mean z of the points' planes, moved up: the negated dv_avg."""
        record = BrainSurfacePoints(points=self.points, cortical_depth=100.0, source="file")
        surface_z = get_surface_z(record, self.meta)
        self.assertAlmostEqual(surface_z, np.mean([-300.0, -300.0, -275.0]) - 100.0)
        self.assertAlmostEqual(surface_z, -self.fit(cortical_depth=100.0)[2])

    def test_stack_plane_zs_of_a_single_plane(self):
        """A stack of one plane has its z stored as a scalar."""
        np.testing.assert_array_equal([-300.0], stack_plane_zs(stack_meta(-300.0)))

    def test_a_stack_of_several_frames_per_slice(self):
        """Its zs repeat each depth, and the stitcher mixed the depths in every plane."""
        self.meta = stack_meta([-300.0, -300.0, -275.0, -275.0, -250.0, -250.0])
        with self.assertRaisesRegex(ValueError, "6 z positions hold 3 depths"):
            self.fit()
        with self.assertRaisesRegex(ValueError, "6 z positions hold 3 depths"):
            stack_plane_zs(self.meta)

    def test_a_stack_of_two_channels(self):
        """The stitcher mixed the interleaved channels, and two depths with them, in each plane."""
        self.meta = stack_meta([-300.0, -275.0, -250.0], channels=[1, 2])
        with self.assertRaisesRegex(ValueError, r"2 channels, \[1, 2\]"):
            self.fit()

    def test_check_stack_planes_names_the_stack(self):
        """Both reasons are given, with the stack they are about."""
        meta = stack_meta([-300.0, -300.0], channels=[1, 2])
        with self.assertRaisesRegex(ValueError, "the planes of SP000's stack have no known depth"):
            check_stack_planes(meta, stack="SP000's stack")
        with self.assertRaises(ValueError) as error:
            check_stack_planes(meta, n_planes=3)
        self.assertIn("several frames per slice", str(error.exception))
        self.assertIn("2 channels", str(error.exception))
        self.assertIn("its tif has 3 planes for 1 depths", str(error.exception))

    def test_check_stack_planes_against_the_tif(self):
        """A tif of fewer planes than depths lacks some, but which is unknown."""
        meta = stack_meta([-300.0, -275.0, -250.0])
        check_stack_planes(meta, n_planes=3)
        with self.assertRaisesRegex(ValueError, "its tif has 2 planes for 3 depths"):
            check_stack_planes(meta, n_planes=2)

    def test_check_stack_planes_of_a_single_plane(self):
        """A stack of one plane and one channel is fine, its z stored as a scalar or not."""
        check_stack_planes(stack_meta(-300.0))
        check_stack_planes(stack_meta([-300.0], channels=[2]))

    def test_a_plane_the_stack_does_not_have(self):
        """A point picked on a plane beyond the stack can't be placed in depth."""
        points = [dict(self.points[0], stack_idx=3)] + self.points[1:]
        with self.assertRaisesRegex(ValueError, "3 planes"):
            self.fit(points=points)


if __name__ == "__main__":
    unittest.main()
