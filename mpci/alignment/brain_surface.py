"""IBL specific definition of the brain surface from the reference stack."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from plane2brain.linalg import plane_normal_form
from plane2brain.core import LinkedCoordinateSystems

if TYPE_CHECKING:
    from mpci.loaders.local import BrainSurfacePoints


def check_stack_planes(
    ref_img_meta: dict, n_planes: int | None = None, stack: str = "the reference stack"
) -> None:
    """Check that every plane of a reference stack holds one known depth.

    The rig's stitcher (`meanImgFromSItiff_stack.m`) averages every n-th raw frame into a
    plane, n being the number of distinct z positions. That gives one depth per plane only if
    a volume holds one frame per depth, of one channel. With several frames per slice, the
    metadata's `zs` repeat each depth, and with more than one channel saved, the channels are
    interleaved frame by frame: either way, every n-th frame falls on other depths, and the
    planes mix depths or come out of order. And where the tif holds fewer planes than there
    are depths, which depths are missing is unknown. In each case no z describes the planes.

    Parameters
    ----------
    ref_img_meta : dict
        Reference image metadata.
    n_planes : int, optional
        The number of planes of the stack's tif, if it is to be checked against the depths.
    stack : str
        Which stack this is, for the error message.

    Raises
    ------
    ValueError
        If the stack was taken with several frames per slice, saved more than one channel, or
        has another number of planes than depths.
    """
    zs = np.atleast_1d(ref_img_meta["scanImageParams"]["hStackManager"]["zs"])
    channels = np.atleast_1d(ref_img_meta["channelSaved"])
    n_depths = len(np.unique(zs))
    reasons = []
    if n_depths < len(zs):
        reasons.append(
            f"its {len(zs)} z positions hold {n_depths} depths, so it took several frames per "
            "slice, which the stitcher mixes into every plane"
        )
    if channels.size > 1:
        reasons.append(
            f"it saved {channels.size} channels, {channels.tolist()}, which the stitcher "
            "interleaves, mixing depths in every plane"
        )
    if n_planes is not None and n_planes != n_depths:
        reasons.append(
            f"its tif has {n_planes} planes for {n_depths} depths, and which depths are missing "
            "is unknown"
        )
    if reasons:
        raise ValueError(
            f"the planes of {stack} have no known depth: {'; '.join(reasons)}. The stack has to "
            "be stitched again from its raw frames"
        )


def stack_plane_zs(ref_img_meta: dict) -> np.ndarray:
    """Return the z position of every plane of a reference stack.

    Plane k of the stitched stack is at the k-th entry of the metadata's `zs`: the stitcher
    writes the planes in the order the stack was taken, see `check_stack_planes`.

    Parameters
    ----------
    ref_img_meta : dict
        Reference image metadata.

    Returns
    -------
    numpy.ndarray
        The ScanImage z of each plane in µm, growing with depth, shape (n_planes,).

    Raises
    ------
    ValueError
        If the stack's planes mix depths, see `check_stack_planes`.
    """
    check_stack_planes(ref_img_meta)
    # NB: a stack of one plane has its zs stored as a scalar
    return np.atleast_1d(ref_img_meta["scanImageParams"]["hStackManager"]["zs"]).astype(float)


def _points_zs(brain_surface_points: BrainSurfacePoints, ref_img_meta: dict) -> np.ndarray:
    """Return the z position of the stack plane each brain surface point was picked on.

    Parameters
    ----------
    brain_surface_points : mpci.loaders.local.BrainSurfacePoints
        The picked points, validated.
    ref_img_meta : dict
        Reference image metadata.

    Returns
    -------
    numpy.ndarray
        The ScanImage z of each point's plane in µm, growing with depth.

    Raises
    ------
    ValueError
        If a point was picked on a plane the stack does not have, or if the stack's planes mix
        depths, see `check_stack_planes`. Its plane count is not checked here: the tif is not
        read.
    """
    zs = stack_plane_zs(ref_img_meta)
    stack_idx = brain_surface_points.stack_idx
    if np.any(stack_idx >= len(zs)):
        raise ValueError(
            f"brain surface points were picked on stack planes {stack_idx.tolist()}, but the "
            f"stack has {len(zs)} planes"
        )
    return zs[stack_idx]


def get_surface_z(brain_surface_points: BrainSurfacePoints, ref_img_meta: dict) -> float:
    """Return the z position of the brain surface at the picked points.

    The points lie `cortical_depth` below the surface, so the surface is that far above the mean
    z of their planes. This is the negated `dv_avg` of `get_brain_surface_normal`.

    Parameters
    ----------
    brain_surface_points : mpci.loaders.local.BrainSurfacePoints
        The picked points, validated, with the depth below the surface they were picked at.
    ref_img_meta : dict
        Reference image metadata.

    Returns
    -------
    float
        The surface's ScanImage z in µm, growing with depth, in the z of the stack's planes.

    Raises
    ------
    ValueError
        If a point was picked on a plane the stack does not have, or if the stack's planes mix
        depths, see `check_stack_planes`. Its plane count is not checked here: the tif is not
        read.
    """
    points_zs = _points_zs(brain_surface_points, ref_img_meta)
    return float(np.mean(points_zs) - brain_surface_points.cortical_depth)


# TODO follow the inversions of the z-axis through the code and check which ones to keep
def get_brain_surface_normal(
    brain_surface_points: BrainSurfacePoints,
    ref_img_meta: dict,
    coordinate_systems_ref: LinkedCoordinateSystems,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate a plane approximating the brain surface from user-selected reference points.

    When the stack does not reach the brain surface, the points are picked on a plane below it,
    and the GUI logs the estimated depth of that plane below the surface (the points'
    `cortical_depth`). The fitted plane is moved up by that depth, so that it lies on the brain
    surface.

    Parameters
    ----------
    brain_surface_points : mpci.loaders.local.BrainSurfacePoints
        The picked points, validated, with the depth below the surface they were picked at.
    ref_img_meta : dict
        Reference image metadata, used to extract stack plane DV positions.
    coordinate_systems_ref : plane2brain.core.LinkedCoordinateSystems
        Coordinate systems for the reference image.

    Returns
    -------
    p_surface : numpy.ndarray
        A point on the fitted surface plane, shape (3,).
    n_surface : numpy.ndarray
        Unit normal of the fitted plane, pointing upwards, shape (3,).
    dv_avg : numpy.ndarray
        Average DV of the brain surface at the selected points in µm, i.e. of the points
        moved up by the cortical depth.

    Raises
    ------
    ValueError
        If a point was picked on a plane the stack does not have, or if the stack's planes mix
        depths, see `check_stack_planes`. Its plane count is not checked here: the tif is not
        read.
    """
    # the position of the voice coil (for z offset calculation)
    # is the same for all stack planes, check here:
    # (could be turned into an assertion)
    # fastz_pos = ref_img_meta["scanImageParams"]["hFastZ"]["position"]
    # the points lie cortical_depth below the surface, and dv, the negated z, grows upwards
    ref_points_dv = (
        -1 * _points_zs(brain_surface_points, ref_img_meta) + brain_surface_points.cortical_depth
    )

    # horizontally average plane between the selected surface points
    dv_avg = np.average(ref_points_dv)

    # the points' positions, from relative to the reference image to µm
    brain_surface_points_rel_um = coordinate_systems_ref.transform(
        brain_surface_points.coords,
        "image",
        "um_global",
    )
    # these are the 3 points on the brain surface, relative, in um
    brain_surface_points_rel_um_3d = np.concatenate(
        [brain_surface_points_rel_um, ref_points_dv[:, np.newaxis]], axis=1
    )
    p_surface, n_surface = plane_normal_form(brain_surface_points_rel_um_3d)
    # invert if pointing downwards
    if n_surface[2] < 0:
        n_surface *= -1

    return p_surface, n_surface, dv_avg
