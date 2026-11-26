import numpy as np
from packaging import version



def patch_imaging_meta(meta: dict) -> dict:
    """
    Patch imaging metadata for compatibility across versions.

    A copy of the dict is NOT returned.

    Parameters
    ----------
    meta : dict
        A folder path that contains a rawImagingData.meta file.

    Returns
    -------
    dict
        The loaded metadata file, updated to the most recent version.
    """
    # 2023-05-17 (unversioned) adds nFrames, channelSaved keys, MM and Deg keys
    ver = version.parse(meta.get('version') or '0.0.0')
    if ver <= version.parse('0.0.0'):
        if 'channelSaved' not in meta:
            meta['channelSaved'] = next((x['channelIdx'] for x in meta.get('FOV', []) if 'channelIdx' in x), [])
        fields = ('topLeft', 'topRight', 'bottomLeft', 'bottomRight')
        for fov in meta.get('FOV', []):
            for unit in ('Deg', 'MM'):
                if unit not in fov:  # topLeftDeg, etc. -> Deg[topLeft]
                    fov[unit] = {f: fov.pop(f + unit, None) for f in fields}
    elif ver == version.parse('0.1.0'):
        for fov in meta.get('FOV', []):
            if 'roiUuid' in fov:
                fov['roiUUID'] = fov.pop('roiUuid')
    # 2024-09-17 Modified the 2 unit vectors for the positive ML axis and the positive AP axis,
    # which then transform [X,Y] coordinates (in degrees) to [ML,AP] coordinates (in MM).
    if ver < version.Version('0.1.5') and 'imageOrientation' in meta:
        pos_ml, pos_ap = meta['imageOrientation']['positiveML'], meta['imageOrientation']['positiveAP']
        center_ml, center_ap = meta['centerMM']['ML'], meta['centerMM']['AP']
        res = meta['scanImageParams']['objectiveResolution']
        # previously [[0, res/1000], [-res/1000, 0], [0, 0]]
        TF = np.linalg.pinv(np.c_[np.vstack([pos_ml, pos_ap, [0, 0]]), [1, 1, 1]]) @ \
            (np.array([[res / 1000, 0], [0, res / 1000], [0, 0]]) + np.array([center_ml, center_ap]))
        TF = np.round(TF, 3)  # handle floating-point error by rounding
        if not np.allclose(TF, meta['coordsTF']):
            meta['coordsTF'] = TF.tolist()
            centerDegXY = np.array([meta['centerDeg']['x'], meta['centerDeg']['y']])
            for fov in meta.get('FOV', []):
                fov['MM'] = {k: (np.r_[np.array(v) - centerDegXY, 1] @ TF).tolist() for k, v in fov['Deg'].items()}

    # 2025-09-09 MLAPDV and brainLocationIds keys nested under provenance keys
    if ver < version.Version('0.2.2'):
        for fov in meta.get('FOV', []):
            if 'center' in fov.get('MLAPDV', {}):
                fov['MLAPDV'] = {'estimate': fov['MLAPDV']}
                fov['brainLocationIds'] = {'estimate': fov['brainLocationIds']}

    assert 'nFrames' in meta, '"nFrames" key missing from meta data; rawImagingData.meta.json likely an old version'
    return meta


def get_circle_offset(
    scanimage_meta: dict, dims: tuple[str, str] = ("X", "Y")
) -> tuple[float, float]:
    """Return the offset of ScanImage's display circle, which marks the craniotomy.

    Read from `SI.hDisplay.circleOffset`. Like the circle's diameter, it is in µm, relative to
    the scan center, so it gives the craniotomy center in plane2brain's "um_global".

    Metadata without the circle, which includes everything acquired with ScanImage 2023, gives
    (0, 0), i.e. the craniotomy is taken to be at the scan center.

    Parameters
    ----------
    scanimage_meta : dict
        ScanImage metadata, e.g. the `rawScanImageMeta` of the reference stack.
    dims : tuple of str
        Axis order of the returned values: ("X", "Y"), ScanImage's order and the default, or
        ("Y", "X"), IBL's.

    Returns
    -------
    tuple of float
        The offset of the circle in µm, ordered according to `dims`.
    """
    prefix = "SI.hDisplay.circleOffset = "
    lines = scanimage_meta["Software"].splitlines()
    value = next((line[len(prefix) :] for line in lines if line.startswith(prefix)), None)
    # NB: fallback to the scan center. ScanImage 2023 no longer writes the display circle, so
    # its metadata has no `SI.hDisplay.circleOffset`. The offset is then taken to be (0, 0),
    # which is what the rig's metadata extraction writes into `centerMM.x/y` in that case, and
    # what this module's former `get_window_center` returned. Metadata without the circle is thus
    # indistinguishable from a circle placed at the scan center.
    if value is None:
        return (0.0, 0.0)
    # stored as a MATLAB row vector in ScanImage's (X, Y) order, e.g. "[300 -50]"
    x, y = (float(element) for element in value.strip().strip("[]").split())
    return (y, x) if dims == ("Y", "X") else (x, y)
