from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from itertools import product
from pathlib import Path
from typing import Literal
from collections import Counter
from datetime import datetime
from urllib.error import HTTPError
from uuid import UUID, uuid4
import shutil

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

import tifffile
from skimage.transform import EuclideanTransform, ProjectiveTransform

from one.api import ONE
import one.alf.io as alfio
from one.alf.spec import to_alf
from one.alf.path import ALFPath

from ibllib.oneibl.data_handlers import (
    ExpectedDataset,
    ServerGlobusDataHandler,
)

from mpci.alignment import brain_surface, reference_image_tools
from mpci.alignment.stack_registration import (
    StackRegistrationError,
    apply_transform,
    evaluate,
    inspect_registration_delta,
    overlap_mask,
    pair_planes_by_depth,
    plot_keypoints,
    register_stacks,
)
from mpci.alyx.tasks import MesoscopeTask, Provenance
from mpci.loaders.local import (
    HISTOLOGY_FILENAME,
    HISTOLOGY_TRANSFORM_FILENAMES,
    HISTOLOGY_TRANSFORM_FOLDER,
    MISSING_DATA_ERRORS,
    MesoscopeLocalDataLoader,
)
from mpci.scanimage.io import get_circle_offset

from iblatlas.atlas import MRITorontoAtlas

from plane2brain import projections
from plane2brain.atlas import ProjectionAtlas
from plane2brain.scanimage import get_image_map, create_images_from_scanimage_meta
from plane2brain.projections import Projection, project_down_from_surface, project_onto_surface
from plane2brain.core import Orientation, Anchor, Plane, Image

# ScanImage metadata stores dimensions in XY order by default, where X is the
# resonant (fast-scan) axis; in our reference image that axis is the second one.
IBL_MESOSCOPE_DEFINITIONS = {
    "scanner_orientation": {"rotation": 0.0, "invert_axis": [True, True, False]},
    "scanimage_dimensions": ("Y", "X"),
}

# the brain surface mesh of the projection atlas, which every surface point and brain normal
# depends on. Pinned here rather than left to plane2brain's defaults, which change; its switches,
# surface_fill_gaps and surface_dequantize, keep plane2brain's defaults
PROJECTION_ATLAS_MESH = {
    "surface_grid_um": 100,
    "surface_smoothing_um": 100,
    "mesh_method": "grid",
}

_logger = logging.getLogger(__name__)


#
# ########  #######  ##     ##
# ##       ##     ## ##     ##
# ##       ##     ## ##     ##
# ######   ##     ## ##     ##
# ##       ##     ##  ##   ##
# ##       ##     ##   ## ##
# ##        #######     ###
#


class MesoscopeFOVAlignment(MesoscopeTask):
    """Assign MLAPDV brain coordinates to the pixels of a mesoscope session's reference stack.

    The session's reference stack is registered to the reference stack of a *reference session*
    of the same subject. Only that reference session has been aligned to histology, so the
    resulting image transform carries the atlas coordinates over to the current session.

    Notes
    -----
    This task is under development: the output signature is not yet final.
    """

    priority = 100
    io_charge = 100
    cpu = -1
    job_size = "large"

    def __init__(
        self,
        *args,
        reference_session_path: Path | None = None,
        one: ONE | None = None,
        reference_collection: str | None = None,
        ref_session_reference_collection: str | None = None,
        interpolation_sigma: float = 25,
        histology_atlas_resolution: Literal[10, 25, 50] = 25,
        projection_atlas_resolution: Literal[10, 25, 50] = 25,
        depth_below_surface_um: float | None = None,
        write_outputs: bool = False,  # for now safety first. FIXME change this eventually
        register_data: bool = False,  # for now safety first. FIXME change this eventually
        debug: bool = False,
        backup: bool = False,
        backup_folder: Path | None = None,
        **kwargs,
    ):
        """Initialize the task with this session's and the reference session's identifiers.

        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to `MesoscopeTask`; the first is the session path.
        reference_session_path : pathlib.Path, optional
            Session path of the histology-aligned reference session of the same subject. If
            not given, neither the lateral shift correction nor the histology lookup can run.
        one : one.api.ONE, optional
            An online ONE instance. A new one is created if not given.
        reference_collection : str, optional
            Collection of this session holding the reference stack, including the `reference`
            folder, e.g. 'raw_imaging_data_00/reference'. Inferred if not given.
        ref_session_reference_collection : str, optional
            The same, for the reference session. Inferred if not given, and only used when
            `reference_session_path` is given.
        interpolation_sigma : float, optional
            Standard deviation, in pixels, of the Gaussian filter applied to the reference
            session's histology grid before interpolation. Default is 25.
        histology_atlas_resolution : {10, 25, 50}, optional
            Atlas resolution, in μm, used for histology-based MLAPDV lookups. Default is 25.
        projection_atlas_resolution : {10, 25, 50}, optional
            Atlas resolution, in μm, used for the surface projection atlas. Default is 25. Its
            surface mesh is set by `PROJECTION_ATLAS_MESH`.
        depth_below_surface_um : float, optional
            Depth below the brain surface, in µm, to place every FOV at, instead of the depth
            measured against the brain surface points. For sessions without usable points,
            whose depth is known otherwise. It replaces the points altogether, so the tilt
            correction is not possible with it. If not given, the depth comes from the points,
            and a session without them cannot be aligned.
        write_outputs : bool, optional
            If True, write the output datasets to disk. Default is False.
        register_data : bool, optional
            If True, register the FOVs on Alyx, and, on a HISTOLOGY run of the reference
            session, the subject's craniotomy. Needs `write_outputs`, as it records what the run
            wrote. Default is False.
        debug : bool, optional
            If True, downsample the pixel grid for faster debugging runs. Default is True.
        backup : bool, optional
            If True, copy a dataset that is about to be overwritten into the backup folder
            first, see `backup_file`. Only has an effect together with `write_outputs`, as
            nothing is overwritten without it. Default is False.
        backup_folder : pathlib.Path, optional
            Root folder the backups are written to, mirroring each file's subject, date,
            number and collection below it. It lives outside any session tree, so that no glob
            over a session folder can reach the copies. Resolved from `location` if not given,
            and only needed when `backup` is set.
        **kwargs : dict
            Keyword arguments forwarded to `MesoscopeTask`.

        Raises
        ------
        ValueError
            If `register_data` is set without `write_outputs`, or if the resolved ONE instance is
            offline.
        """
        # registering on Alyx records what the run wrote, e.g. the brain locations register_fovs
        # reads back from disk, so a run that writes nothing must not register anything
        if register_data and not write_outputs:
            raise ValueError(
                "register_data needs write_outputs: a run that writes no outputs has nothing to "
                "register"
            )
        super().__init__(*args, one=one or ONE(), **kwargs)

        if self.one.offline:
            raise ValueError("MesocopeFOVAlignment task requires an online ONE instance")

        self.eid = self.one.path2eid(self.session_path)

        # reading is delegated to one loader per session; the loaders only read what is on
        # disk, see the staging section below for the reference session's files
        self.data_loader = MesoscopeLocalDataLoader(self.session_path, reference_collection)

        self.ref_session_path = None
        self.ref_session_eid = None
        self.reference_data_loader = None
        if reference_session_path is not None:
            self.ref_session_path = ALFPath(reference_session_path)
            self.reference_data_loader = MesoscopeLocalDataLoader(
                self.ref_session_path, ref_session_reference_collection
            )
            # the loaders are ONE-free, so resolving the reference session is done here
            self.ref_session_eid = self.one.path2eid(self.ref_session_path)

        # the atlas is a dependency of this task rather than data of the session it processes,
        # so it is loaded here: a task that cannot get one cannot do its job at all
        self.histology_atlas = MRITorontoAtlas(res_um=histology_atlas_resolution)

        # processing parameters and flags
        self.interpolation_sigma = interpolation_sigma
        self.projection_atlas_resolution = projection_atlas_resolution
        self.write_outputs = write_outputs
        self.register_data = register_data
        self.debug = debug
        self.depth_below_surface_um = depth_below_surface_um

        # backups live outside any session tree, so that no glob over a session can pick them
        # up; where that is depends on where the task runs
        self.backup = backup
        if self.backup and backup_folder is None:
            match self.location:
                case "server":
                    backup_folder = Path("/mnt/s0/Data/backups")
                case "local":
                    backup_folder = Path.home() / "backups"
                case _:
                    raise NotImplementedError(
                        f"no backup folder defined for location {self.location!r}"
                    )
        self.backup_folder = backup_folder

        _logger.info(
            "Initialized %s for %s (reference session: %s)",
            type(self).__name__,
            self.session_path,
            self.ref_session_path,
        )

    #
    #  ######  ########    ###     ######   #### ##    ##  ######
    # ##    ##    ##      ## ##   ##    ##   ##  ###   ## ##    ##
    # ##          ##     ##   ##  ##         ##  ####  ## ##
    #  ######     ##    ##     ## ##   ####  ##  ## ## ## ##   ####
    #       ##    ##    ######### ##    ##   ##  ##  #### ##    ##
    # ##    ##    ##    ##     ## ##    ##   ##  ##   ### ##    ##
    #  ######     ##    ##     ##  ######   #### ##    ##  ######
    #
    # The loaders only read what is already on disk. The reference session is not part of this
    # task's signature, so no data handler stages it: its reference stack and metadata are read
    # where they lie, and the histology and its transform are fetched into it when missing.
    # Each method below guarantees that the matching `available()` of `reference_data_loader`
    # is true once it returns, or raises.
    #

    @property
    def is_reference_session(self) -> bool:
        """bool: whether this session is its own reference session.

        The reference session is the one whose reference stack was aligned to the histology.
        """
        return (
            self.ref_session_path is not None
            and self.ref_session_path.session_parts == self.session_path.session_parts
        )

    def _assert_reference_session(self, what: str) -> None:
        """Raise if no reference session is available for whatever is about to be reached.

        Parameters
        ----------
        what : str
            What was being reached, for the error message.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path.
        """
        if self.reference_data_loader is None:
            raise ValueError(f"cannot reach {what}: no reference session path was given")

    def ensure_local_reference_session_reference_stack(self) -> Path:
        """Return the path of the reference session's reference stack, which has to be on disk.

        Returns
        -------
        pathlib.Path
            Path the loader reads the `referenceImage.stack` tif from.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path.
        FileNotFoundError
            If no reference stack is found.
        """
        self._assert_reference_session("the reference session's reference stack")
        return self._reference_collection_file(
            self.reference_data_loader.reference_stack, "reference stack"
        )

    def ensure_local_reference_session_reference_stack_metadata(self) -> Path:
        """Return the path of the reference session's reference stack metadata, on disk.

        Returns
        -------
        pathlib.Path
            Path the loader reads the `referenceImage.meta.json` from.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path.
        FileNotFoundError
            If no reference stack metadata is found.
        """
        self._assert_reference_session("the reference session's reference stack metadata")
        return self._reference_collection_file(
            self.reference_data_loader.reference_stack_metadata, "reference stack metadata"
        )

    def _reference_collection_file(self, loader, what: str) -> Path:
        """Return the path of one file of the reference session's reference collection.

        Parameters
        ----------
        loader : mpci.loaders.local.DataLoader
            The loader of `reference_data_loader` that reads the file, e.g. its
            `reference_stack`.
        what : str
            What the file is, for the error message.

        Returns
        -------
        pathlib.Path
            Path the loader reads the file from.

        Raises
        ------
        FileNotFoundError
            If the file is not in the reference session's reference collection.
        """
        if not loader.available():
            raise FileNotFoundError(
                f"no {what} in the reference session's {self.reference_data_loader.reference_path}"
            )
        return loader.path()

    def ensure_local_reference_session_histology(self, clobber: bool = False) -> Path:
        """Make the reference session's histology readable, and return its path.

        This is the file created by the histology pipeline, one per subject. It contains a
        uint16 array with shape (h, w, 3), comprising Allen atlas image volume indices for
        dimensions representing (ml, ap, dv). The first two dimensions (h, w) should equal
        those of the reference stack.

        If it is not in the reference session's reference collection, it is downloaded there
        over HTTP, from the reference session's folder in the data server's histology folder.
        That writes into the reference session whatever `write_outputs` says: it stages an
        input rather than writing an output. A copy that is already there is used as it is, and
        logged with its date and size; it is not compared with the server's.

        Parameters
        ----------
        clobber : bool
            If True, download the file again even if a copy is there.

        Returns
        -------
        pathlib.Path
            Path the loader reads the histology from, i.e.
            `reference_data_loader.histology.path`.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path.
        FileNotFoundError
            If the data server has no histology for the reference session.
        """
        self._assert_reference_session("the reference session's histology")
        histology = self.reference_data_loader.histology
        if clobber or not histology.available():
            lab = self.one.get_details(self.ref_session_path)["lab"]
            remote = f"{lab}/{self.ref_session_path.session_path_short()}/{HISTOLOGY_FILENAME}"
            download = self._download_from_histology_server([remote], next_to=histology.path)
            downloaded = download / HISTOLOGY_FILENAME
            if not downloaded.exists():
                shutil.rmtree(download)
                raise RuntimeError(f"downloading {remote} produced no {HISTOLOGY_FILENAME}")
            # the rename is atomic: another run of the subject sees either no file or all of it
            os.replace(downloaded, histology.path)
            download.rmdir()
        self._log_staged(histology.path)
        return histology.path

    def ensure_local_reference_session_histology_transform(self) -> Path:
        """Make the registration of the subject's cleared brain readable, and return its path.

        This is brainregister's `ARA2sample` folder, one per subject. It is kept with the
        histology, in the reference session's reference collection. If it is not there, its two
        parameter files are downloaded over HTTP, from the subject's folder in the data server's
        histology folder. As for the histology, this does not depend on `write_outputs`, and a
        folder that is already there is used as it is.

        Returns
        -------
        pathlib.Path
            Path the loader reads the registration from, i.e.
            `reference_data_loader.histology_transform.path`.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path.
        FileNotFoundError
            If the data server has no registration for the subject.
        """
        self._assert_reference_session("the subject's histology transform")
        transform_loader = self.reference_data_loader.histology_transform
        if not transform_loader.available():
            lab = self.one.get_details(self.ref_session_path)["lab"]
            remote_folder = Path(
                lab, self.ref_session_path.subject, HISTOLOGY_TRANSFORM_FOLDER
            ).as_posix()
            download = self._download_from_histology_server(
                [f"{remote_folder}/{filename}" for filename in HISTOLOGY_TRANSFORM_FILENAMES],
                next_to=transform_loader.path,
            )
            # the folder appears only once both files are in it, so it never looks complete
            # before it is; another run of the subject may have put it in place meanwhile
            try:
                os.rename(download, transform_loader.path)
            except OSError:
                shutil.rmtree(download)
                if not transform_loader.available():
                    raise
        for filename in HISTOLOGY_TRANSFORM_FILENAMES:
            self._log_staged(transform_loader.path / filename)
        return transform_loader.path

    def _download_from_histology_server(self, remote_paths: list[str], next_to: Path) -> Path:
        """Download files from the data server's histology folder into a temporary folder.

        The temporary folder is created next to the file or folder the download is for, on the
        same file system, so that the caller can rename the download into place atomically.

        Parameters
        ----------
        remote_paths : list of str
            The files to download, relative to the histology folder's root, e.g.
            'cortexlab/SP058/2024-08-14/001/referenceImage.mlapdv.npy'.
        next_to : pathlib.Path
            Where the download will go; the temporary folder is created in its parent folder.

        Returns
        -------
        pathlib.Path
            The temporary folder, holding the downloaded files under their own names.

        Raises
        ------
        FileNotFoundError
            If the server does not have one of the files (HTTP 404). Any other error, e.g. the
            server not being reachable, is raised as it is.
        """
        next_to.parent.mkdir(parents=True, exist_ok=True)
        download = Path(tempfile.mkdtemp(prefix=f".{next_to.name}.", dir=next_to.parent))
        server = f"{self.one.alyx._par.HTTP_DATA_SERVER}/histology"
        try:
            for remote in remote_paths:
                _logger.info("downloading %s/%s into %s", server, remote, next_to.parent)
                self.one.alyx.download_file(f"{server}/{remote}", target_dir=download)
        except HTTPError as e:
            shutil.rmtree(download)
            if e.code == 404:
                raise FileNotFoundError(f"not on the data server: {server}/{remote}") from e
            raise
        except BaseException:
            shutil.rmtree(download, ignore_errors=True)
            raise
        return download

    @staticmethod
    def _log_staged(path: Path) -> None:
        """Log which staged file a run uses, with its date and size.

        A staged copy is never compared with the server's, so the log is how to tell which
        version a run used.

        Parameters
        ----------
        path : pathlib.Path
            The staged file.
        """
        stat = path.stat()
        _logger.info(
            "using %s, modified %s, %d bytes",
            path,
            datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            stat.st_size,
        )

    def _fetch_histology_via_globus(self, clobber: bool = False) -> Path:
        """Fetch the reference session's histology by the earlier routes. Not called.

        Kept for reference, as it was before the histology was fetched over HTTP only:
        - a data handler, asked for the histology as an input dataset, which cannot deliver it,
          as the histology is not registered on Alyx;
        - a Globus transfer from a hand-mounted histology endpoint, whose destination leaves out
          the subject folder (`local_file.parts[-5:]` should be `parts[-6:]`), see
          `scripts/todo_alignment.md`;
        - and HTTP, as the last resort.

        Parameters
        ----------
        clobber : bool
            If True, fetch the file again even if a copy is there.

        Returns
        -------
        pathlib.Path
            Path the loader reads the histology from.
        """
        self._assert_reference_session("the reference session's histology")
        if not clobber and self.reference_data_loader.histology.available():
            return self.reference_data_loader.histology.path

        signature = {
            "input_files": [
                ExpectedDataset.input(
                    HISTOLOGY_FILENAME, self.reference_data_loader.reference_collection, True
                )
            ],
            "output_files": [],
        }
        if self.location == "server" and self.force:
            handler = ServerGlobusDataHandler(self.ref_session_path, signature, one=self.one)
        else:
            handler = self.data_handler.__class__(self.ref_session_path, signature, one=self.one)
        handler.setUp()

        _logger.info(
            "Looking for reference MLAPDV in %s",
            self.reference_data_loader.reference_path,
        )
        # NB: The local reference folder is expected to exist after handler.setUp()
        local_file = self.reference_data_loader.histology.path

        if not local_file.exists():
            _logger.warning("getting histology via data handler failed!")

        if clobber or not local_file.exists():
            _logger.info("attempting to download histology file from flatiron")
            assert self.one, "ONE required"
            local_file.parent.mkdir(parents=True, exist_ok=True)
            lab = self.one.get_details(self.ref_session_path)["lab"]
            remote_file = f"{lab}/{self.ref_session_path.session_path_short()}/{local_file.name}"
            try:
                # the histology folder is not part of the standard endpoints, so mount it as its own
                handler = ServerGlobusDataHandler(
                    self.ref_session_path,
                    {"input_files": [], "output_files": []},
                    one=self.one,
                )
                endpoint_id = next(
                    v["id"]
                    for k, v in handler.globus.endpoints.items()
                    if k.startswith("flatiron")
                )
                handler.globus.add_endpoint(
                    endpoint_id, label="flatiron_histology", root_path="/histology/"
                )
                handler.globus.mv(
                    "flatiron_histology",
                    "local",
                    [remote_file],
                    ["/".join(local_file.parts[-5:])],
                )
                assert local_file.exists(), f"failed to download {remote_file} to {local_file}"
            except Exception as e:
                _logger.error(f"Failed to download via Globus: {e}, attempting via HTTP")
                remote_file = f"{self.one.alyx._par.HTTP_DATA_SERVER}/histology/" + remote_file
                _logger.warning(f"Using HTTP download for {remote_file}")
                local_file = self.one.alyx.download_file(remote_file, target_dir=local_file.parent)
                assert local_file.exists(), f"failed to download {remote_file} to {local_file}"

        # whatever route got it here, it has to have landed where the loader reads it from
        histology_path = self.reference_data_loader.histology.path
        assert self.reference_data_loader.histology.available(), (
            f"histology ended up at {local_file} rather than at {histology_path}"
        )
        return histology_path

    def backup_file(self, filepath: Path) -> Path:
        """Copy a dataset into the backup folder, before it is overwritten.

        The backup mirrors the file's subject, date, number and collection, rooted at
        `backup_folder` instead of the data repository. Living outside every session tree is
        what makes the copies safe: no glob over a session folder - whether this codebase's or
        an unknown one's - can reach them, so nothing has to be tolerant of a backup suffix.

        The name carries a timestamp, so that repeated runs keep every backup rather than the
        second one overwriting the pristine original with an already processed file. It goes
        before the extension, which is left in place so the copy stays readable by whatever
        reads the original.

        Parameters
        ----------
        filepath : pathlib.Path
            File to copy, inside a session folder. It has to exist; the copy is taken as it
            is, nothing is written to it.

        Returns
        -------
        pathlib.Path
            Path of the copy, e.g. a file at
            '/mnt/s0/Data/Subjects/SP058/2024-07-24/001/alf/FOV_00/mpciMeanImage.mlapdv.npy'
            backed up to '<backup_folder>/SP058/2024-07-24/001/alf/FOV_00/
            mpciMeanImage.mlapdv.20260831T140322.npy'.

        Raises
        ------
        ValueError
            If no backup folder was resolved, i.e. the task was constructed neither with
            `backup` nor with an explicit `backup_folder`, or if `filepath` holds no session
            path to mirror.
        FileNotFoundError
            If `filepath` does not exist.
        """
        if self.backup_folder is None:
            raise ValueError("cannot back up: no backup folder was resolved for this task")

        # subject, date, number and collection are all mirrored, so the backup sits at the same
        # place below `backup_folder` as the original does below the data repository
        filepath = ALFPath(filepath)
        filepath_backup = (
            self.backup_folder / filepath.session_path_short() / filepath.relative_to_session()
        )
        # the timestamp goes before the extension rather than after it, so that repeated runs
        # keep every backup while the copy stays readable by whatever reads the original
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        filepath_backup = filepath_backup.with_suffix(f".{timestamp}{filepath_backup.suffix}")
        filepath_backup.parent.mkdir(parents=True, exist_ok=True)
        if filepath_backup.exists():
            # paranoia safe (it should never exist)
            raise FileExistsError(f"trying to backup to {filepath_backup} but it already exists")
        shutil.copy2(filepath, filepath_backup)
        _logger.info("backed up %s to %s", filepath, filepath_backup)
        return filepath_backup

    @property
    def signature(self) -> dict:
        I = ExpectedDataset.input  # noqa
        signature = {
            "input_files": [
                I("_ibl_rawImagingData.meta.json", self.device_collection, True),
                I(
                    "referenceImage.stack.tif", "raw_imaging_data_??/reference", True, unique=True
                ),  # FIXME this will fail at sessions with multiple reference stacks
                I("referenceImage.meta.json", "raw_imaging_data_??/reference", True, unique=True),
                I(
                    "referenceImage.points.json",
                    "raw_imaging_data_??/reference",
                    False,
                    unique=True,
                ),  # TODO deal with the updating of the raw_imaging_metadata with the reference points
            ],
            # the names carry the run's provenance, which is only known once `_run` has inferred
            # the corrections: 'mpciMeanImage.mlapdv.npy' and
            # 'mpciMeanImage.brainLocationIds_ccf_2017.npy' on a HISTOLOGY run, with an
            # '_estimate' suffix on an ESTIMATE run. The patterns match either. Only a HISTOLOGY
            # run writes the reference stack metadata, to record the craniotomy center
            "output_files": [
                ("mpciMeanImage.brainLocationIds*.npy", "alf/FOV_*", True),
                ("mpciMeanImage.mlapdv*.npy", "alf/FOV_*", True),
                ("_ibl_rawImagingData.meta.json", self.device_collection, True),
                ("referenceImage.meta.json", "raw_imaging_data_??/reference", False),
            ],
        }
        return signature

    #
    # ########  ##     ## ##    ##
    # ##     ## ##     ## ###   ##
    # ##     ## ##     ## ####  ##
    # ########  ##     ## ## ## ##
    # ##   ##   ##     ## ##  ####
    # ##    ##  ##     ## ##   ###
    # ##     ##  #######  ##    ##
    #

    def _run(self, corrections: dict = None) -> list[Path]:
        """Align this session's FOVs to the atlas and write the mean-image datasets.

        The provenance is set from what could be loaded: HISTOLOGY if the reference session's
        histology volume is available, ESTIMATE otherwise. It determines the suffix of the
        output datasets, and only a HISTOLOGY run updates the craniotomy center.

        Writing to disk requires `write_outputs` and registering to Alyx requires
        `register_data`; the returned paths are the same either way. With `backup` set, any
        dataset that is about to be overwritten is copied aside first, see `backup_file`.

        Returns
        -------
        list of pathlib.Path
            The raw imaging metadata files and the per-FOV mean-image datasets, to register.
        """
        _logger.info("Starting FOV alignment run for %s", self.session_path)

        # what the data supports decides both the corrections and the provenance: the FOVs are
        # placed by geometry alone unless histology data is available
        corrections = corrections or self.infer_possible_corrections()

        self.provenance = (
            Provenance.HISTOLOGY if corrections["use_histology"] else Provenance.ESTIMATE
        )
        _logger.info("Provenance set to %s", self.provenance.name)

        # Load main meta, already patched to the current version by the loader
        meta_files = self.data_loader.raw_imaging_metadata.paths()
        meta = self.data_loader.raw_imaging_metadata.load()
        _logger.debug("loaded raw imaging metadata from %d file(s)", len(meta_files))

        # this encapsulates the entire alignment pipeline
        _logger.info("Running FOV alignment with corrections: %s", corrections)
        self.projection = self.align_FOVs(**corrections, debug=self.debug)
        _logger.info(
            "Alignment computed coordinates for %d FOV(s)", len(self.projection.plane.images)
        )

        # a HISTOLOGY run records where the reference session's histology puts the craniotomy
        # center. align_FOVs looks the center up itself, so nothing reads the record back
        if self.provenance is Provenance.HISTOLOGY:
            ref_image_meta = self.data_loader.reference_stack_metadata.load()
            ref_img_histo_mlapdv, _ = self.load_histology_mlapdv()
            center_mlap = self.get_craniotomy_center(ref_img_histo_mlapdv)
            if self.write_outputs:
                self.write_craniotomy_center(ref_image_meta, center_mlap)
            # the center and the brain normal are the same for every session of the subject, so
            # only the reference session, whose histology they come from, writes them to Alyx.
            # The projection's normal was taken at this same center
            if self.register_data and self.is_reference_session:
                self.register_subject_craniotomy(
                    ref_image_meta, center_mlap, self.projection.plane.normal
                )

            # carried over into this session's metadata, which is written once further below,
            # after the FOV locations have been added too
            meta["centerMM"] = ref_image_meta["centerMM"]

            # Add reference meta data to meta_files list for registration on alyx
            meta_files.append(self.data_loader.reference_stack_metadata.path())

        # the metadata of the first imaging bout stands in for all of them, which only holds
        # if the scanimage content needed here is consistent across the files
        raw_imaging_meta = self.data_loader.raw_imaging_metadata.load()
        self.data_loader.raw_imaging_metadata.validate(raw_imaging_meta)
        fov_map = self.get_fov_map(raw_imaging_meta)

        # store the outputs
        _logger.info(
            "Computing mean-image MLAPDV and brain location datasets for %d FOV(s)", len(fov_map)
        )
        mean_images_mlapdv = {}
        mean_images_ids = {}
        # for fov_name, fov_uuid in zip(fov_map["fov_name"], fov_map["uuid"]):
        for i, row in fov_map.iterrows():
            fov_name = row["fov_name"]
            fov_index = row["index"]

            # reshape the projected coordinates into an image, sized by the image object rather
            # than the metadata, so that coarsened debug images reshape too
            # plane2brain could be a .as_image() function
            size_px = self.projection.plane.images[fov_index].size_px
            mean_image_mlapdv = np.reshape(
                self.projection.coordinates["in_brain"][fov_index], (*size_px, 3)
            )
            mean_images_mlapdv[fov_name] = mean_image_mlapdv
            # convert to IDs
            mean_images_ids[fov_name] = self.histology_atlas.get_labels(
                mean_image_mlapdv / 1e6, mode="clip"
            )

        # the FOV locations are added to the metadata in place, and written back below; this is
        # also what `register_fovs` reads the FOV corners off
        self.update_metadata_locations(meta, mean_images_mlapdv, mean_images_ids)

        # write the metadata back, now carrying both the FOV locations and, on a HISTOLOGY run,
        # the resolved craniotomy center - only the first file is written, as only the first is
        # read back
        if self.write_outputs:
            if meta_files[0].exists() and self.backup:
                self.backup_file(meta_files[0])
            _logger.info("writing updated metadata to %s", meta_files[0])
            with open(meta_files[0], "w") as fp:
                json.dump(meta, fp)
        else:
            _logger.info("would have written updated metadata to %s", meta_files[0])

        # Save the mean image datasets
        provenance_suffix = (
            "" if self.provenance is Provenance.HISTOLOGY else self.provenance.name.lower()
        )
        # storing all outputs
        mean_image_files = []

        # for fov_name, fov_uuid in zip(fov_map["fov_name"], fov_map["uuid"]):
        for i, row in fov_map.iterrows():
            fov_name = row["fov_name"]
            alf_path = self.session_path.joinpath("alf", fov_name)
            alf_path.mkdir(parents=True, exist_ok=True)

            # mpciMeanImage.mlapdv
            filepath = alf_path / to_alf(
                "mpciMeanImage",
                "mlapdv",
                "npy",
                timescale=provenance_suffix,
            )
            mean_image_files.append(filepath)
            if self.write_outputs:
                if filepath.exists() and self.backup:
                    self.backup_file(filepath)
                np.save(filepath, mean_images_mlapdv[fov_name])
                _logger.info("wrote %s", filepath)
            else:
                _logger.info("would have written %s", filepath)

            # mpciMeanImage.brainLocatoinIds
            filepath = alf_path / to_alf(
                "mpciMeanImage",
                "brainLocationIds",
                "npy",
                timescale=("ccf", "2017", provenance_suffix),
            )
            mean_image_files.append(filepath)
            if self.write_outputs:
                if filepath.exists() and self.backup:
                    self.backup_file(filepath)
                np.save(filepath, mean_images_ids[fov_name])
                _logger.info("wrote %s", filepath)
            else:
                _logger.info("would have written %s", filepath)

        # Register FOVs in Alyx
        if self.register_data:
            _logger.info("Registering %d FOV(s) to Alyx", len(fov_map))
            self.register_fovs(meta, self.provenance)
        else:
            _logger.debug("register_data is False, skipping FOV registration")

        _logger.info("Finished FOV alignment run for %s", self.session_path)
        return sorted([*meta_files, *mean_image_files])

    #
    # ########  ########   #######   ######  ########  ######   ######  #### ##    ##  ######
    # ##     ## ##     ## ##     ## ##    ## ##       ##    ## ##    ##  ##  ###   ## ##    ##
    # ##     ## ##     ## ##     ## ##       ##       ##       ##        ##  ####  ## ##
    # ########  ########  ##     ## ##       ######    ######   ######   ##  ## ## ## ##   ####
    # ##        ##   ##   ##     ## ##       ##             ##       ##  ##  ##  #### ##    ##
    # ##        ##    ##  ##     ## ##    ## ##       ##    ## ##    ##  ##  ##   ### ##    ##
    # ##        ##     ##  #######   ######  ########  ######   ######  #### ##    ##  ######
    #

    def load_histology_mlapdv(self) -> tuple[np.ndarray, np.ndarray]:
        """Fetch the reference session's histology and resolve it to MLAPDV coordinates.

        The file holds Allen atlas volume indices as they are stored on disk; turning those
        into coordinates needs the atlas, which is why it happens here rather than in a loader.

        Returns
        -------
        numpy.ndarray
            Array with shape (h, w, 3) holding the (ml, ap, dv) coordinates in μm of each
            pixel of the reference session's reference image. Pixels without histology, stored
            as all zeros in the file, are NaN.
        numpy.ndarray
            Array with shape (h, w, 3) holding the corresponding Allen atlas volume indices,
            with the AP axis flipped (index i of n becomes n - 1 - i) to match the atlas volume
            orientation. Pixels without histology are not marked here.

        Raises
        ------
        ValueError
            If the task was constructed without a reference session path, or if the histology
            does not hold one atlas index triplet per reference image pixel.
        """
        _logger.debug("resolving reference session histology to MLAPDV coordinates")
        self.ensure_local_reference_session_histology()
        ccf_idx = self.reference_data_loader.histology.load()
        self.reference_data_loader.histology.validate(ccf_idx)
        atlas = self.histology_atlas
        # the file holds all zeros where a pixel has no histology; read literally, that would be
        # the corner voxel of the atlas
        missing = (ccf_idx == 0).all(axis=-1)

        # flip the ap axis to match the atlas volume orientation: of n voxels, index i becomes
        # n - 1 - i, the convention of ibl-brain-transforms
        n_ap = atlas.label.shape[0]
        ccf_idx[:, :, 1] = (n_ap - 1 - ccf_idx[:, :, 1].astype("int64")).astype(ccf_idx.dtype)
        ref_img_histo_mlapdv = (
            atlas.ccf2xyz(ccf_idx * atlas.res_um, ccf_order="mlapdv") * 1e6
        )  # m -> μm
        ref_img_histo_mlapdv[missing] = np.nan
        _logger.debug("resolved histology MLAPDV grid with shape %s", ref_img_histo_mlapdv.shape)
        return ref_img_histo_mlapdv, ccf_idx

    def get_craniotomy_center(self, ref_img_histo_mlapdv: np.ndarray) -> np.ndarray:
        """Look up the craniotomy center in the reference session's histology.

        The craniotomy is marked in ScanImage with a circle, whose offset from the scan center
        is stored in the metadata. The reference session's circle is converted to a pixel of
        its reference image, through the same coordinate system that places every FOV pixel,
        and the histology is read at that pixel, without smoothing.

        The center is a property of the craniotomy, not of a session, so every session of a
        subject gets the same value.

        Parameters
        ----------
        ref_img_histo_mlapdv : numpy.ndarray
            Array with shape (h, w, 3) holding the (ml, ap, dv) coordinates in μm of each
            pixel of the reference session's reference image, from `load_histology_mlapdv`.

        Returns
        -------
        numpy.ndarray
            The (ml, ap) coordinates in μm of the craniotomy center.
        """
        self.ensure_local_reference_session_reference_stack_metadata()
        ref_meta = self.reference_data_loader.reference_stack_metadata.load()
        dims = IBL_MESOSCOPE_DEFINITIONS["scanimage_dimensions"]

        # the histology holds one value per pixel of the reference session's reference image,
        # so its shape is that image's size
        ref_image = reference_image_tools.create_reference_image(
            ref_meta["rawScanImageMeta"], np.array(ref_img_histo_mlapdv.shape[:2]), dims=dims
        )
        circle_um = np.array(get_circle_offset(ref_meta["rawScanImageMeta"], dims=dims))
        circle_px = ref_image.coordinate_systems.transform(
            circle_um[np.newaxis, :], "um_global", "pixel"
        )[0]
        row, col = np.round(circle_px).astype(int)
        center_mlap = ref_img_histo_mlapdv[row, col, :2]

        _logger.info(
            "Craniotomy center at pixel (%d, %d): target (%.3f, %.3f) mm, histology (%.3f,"
            " %.3f) mm",
            row,
            col,
            ref_meta["centerMM"]["ML"],
            ref_meta["centerMM"]["AP"],
            *(center_mlap / 1e3),
        )
        return center_mlap

    @staticmethod
    def coarsen_image(image: Image, n_px: int = 16) -> Image:
        """Return a copy of an image with a coarse pixel grid of the same extent, for debugging.

        The first and last pixel along each axis stay where they are in the original image,
        so the corners of the projected image match those of a full run.

        Parameters
        ----------
        image : plane2brain.core.Image
            The full-resolution image, not yet added to a plane.
        n_px : int
            Number of pixels along each axis of the coarse grid. Default is 16.

        Returns
        -------
        plane2brain.core.Image
            The coarse image, with size (n_px, n_px) and no depth below surface assigned.
        """
        size_px = np.full(2, n_px)
        coordinate_systems = copy.deepcopy(image.coordinate_systems)
        # stretch the pixel axes so that the coarse grid spans the original first to last pixel
        scale = (image.size_px - 1) / (size_px - 1)
        pixel = coordinate_systems.get("pixel")
        pixel.basis = pixel.basis @ np.diag(scale)
        return Image(size_px, coordinate_systems)

    @staticmethod
    def interpolate_histology(
        histo_mlapdv: np.ndarray,
        sigma: float | None = None,
    ) -> RegularGridInterpolator:
        """Build a linear interpolator for the ML/AP histology coordinates over pixel space.

        Only the ML and AP channels are interpolated; DV is dropped, since depth below the
        brain surface is derived separately (from the reference stack and atlas surface).

        Parameters
        ----------
        histo_mlapdv : numpy.ndarray
            Array with shape (h, w, 3) holding the (ml, ap, dv) coordinates in μm of each
            pixel of the reference session's reference image, from `load_histology_mlapdv`.
        sigma : float, optional
            Standard deviation, in pixels, of the Gaussian filter applied to the ML/AP grid
            before building the interpolator. Missing (NaN) pixels are left out of the
            smoothing and stay missing. If None, no smoothing is applied.

        Returns
        -------
        scipy.interpolate.RegularGridInterpolator
            Interpolator mapping a (row, column) pixel position to its (ml, ap) coordinate.
            Extrapolates for positions outside the grid. Positions whose interpolation cell
            touches a missing pixel are NaN.
        """
        grid = histo_mlapdv[:, :, :-1]

        xs = np.arange(grid.shape[0])
        ys = np.arange(grid.shape[1])

        if sigma is not None:
            # normalized convolution: missing pixels add neither value nor weight to their
            # neighbours, and stay missing themselves
            missing = np.isnan(grid)
            weights = gaussian_filter((~missing).astype(float), sigma=(sigma, sigma, 0))
            grid = gaussian_filter(np.where(missing, 0.0, grid), sigma=(sigma, sigma, 0)) / weights
            grid[missing] = np.nan

        interpolator = RegularGridInterpolator(
            (xs, ys),
            grid,
            method="linear",
            bounds_error=False,
            # fill_value=np.nan,
            fill_value=None,  # this should lead to extrapolation
        )
        return interpolator

    @staticmethod
    def check_reference_stack(session_path: Path, loader: MesoscopeLocalDataLoader) -> None:
        """Check that every plane of a session's reference stack has a known depth.

        Its planes mix depths if the stack took several frames per slice or saved more than one
        channel, and where its tif has another number of planes than it has depths, which
        depths the planes are is unknown. Such a stack is of no use where the depth of its
        planes counts: for the brain surface points picked on it, and for the lateral
        correction.

        Parameters
        ----------
        session_path : pathlib.Path
            The session the stack belongs to, for the error message.
        loader : mpci.loaders.local.MesoscopeLocalDataLoader
            The session's data loader, which reads the stack's metadata and the shape of its
            tif.

        Raises
        ------
        ValueError
            If the planes of the stack have no known depth, see
            `mpci.alignment.brain_surface.check_stack_planes`.
        """
        brain_surface.check_stack_planes(
            loader.reference_stack_metadata.load(),
            n_planes=loader.reference_stack.shape()[0],
            stack=f"the reference stack of {session_path}",
        )

    def _reference_stack_has_depths(
        self, session_path: Path, loader: MesoscopeLocalDataLoader, consequence: str
    ) -> bool:
        """Report whether a session's reference stack passes `check_reference_stack`.

        Parameters
        ----------
        session_path : pathlib.Path
            The session the stack belongs to.
        loader : mpci.loaders.local.MesoscopeLocalDataLoader
            The session's data loader.
        consequence : str
            What a stack that fails means, for the warning.

        Returns
        -------
        bool
            True if every plane of the stack has a known depth. False, with a warning, if not,
            or if the stack or its metadata can't be read.
        """
        try:
            self.check_reference_stack(session_path, loader)
        except MISSING_DATA_ERRORS as e:
            _logger.warning("%s: %s", consequence, e)
            return False
        return True

    def get_plane_depths_below_surface(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the depth below the brain surface of every plane of both reference stacks.

        The lateral correction pairs the planes of this session's reference stack with those of
        the reference session's by these depths. Each stack's surface is placed with its own
        brain surface points, cortical depth included.

        Returns
        -------
        tuple of numpy.ndarray, or None
            The depths of this session's planes and of the reference session's, in µm, positive
            below the surface. None, with a warning, where either stack's surface is unknown:
            without brain surface points, or with a depth given to the task in place of this
            session's points.

        Raises
        ------
        ValueError
            If the planes of either stack have no known depth, see `check_reference_stack`.
        """
        if self.depth_below_surface_um is not None:
            _logger.warning(
                "a depth below the surface was given in place of the brain surface points of "
                "%s: the reference stacks' planes are paired by index",
                self.session_path,
            )
            return None

        depths = []
        for session_path, loader in (
            (self.session_path, self.data_loader),
            (self.ref_session_path, self.reference_data_loader),
        ):
            surface_points = loader.brain_surface_points
            if not surface_points.available():
                _logger.warning(
                    "no brain surface points for %s: the reference stacks' planes are paired by "
                    "index",
                    session_path,
                )
                return None
            # points that are there but invalid raise here
            brain_surface_points = surface_points.load()
            surface_points.validate(brain_surface_points)

            self.check_reference_stack(session_path, loader)
            stack_meta = loader.reference_stack_metadata.load()
            zs = brain_surface.stack_plane_zs(stack_meta)
            depths.append(zs - brain_surface.get_surface_z(brain_surface_points, stack_meta))
        return depths[0], depths[1]

    def register_reference_stacks(
        self,
        ref_stack_path: str | Path,
        ref_sess_ref_stack_path: str | Path,
        plane_depths: tuple[np.ndarray, np.ndarray] | None = None,
        display: bool = False,
        save_plots: bool = False,
        save_transform: bool = False,
    ) -> ProjectiveTransform:
        """Find the image transform mapping this session's reference stack onto the reference session's .

        Note that this is *image* registration, not dataset registration to Alyx.

        Parameters
        ----------
        ref_stack_path : str or pathlib.Path
            Path of this session's reference stack, the stack that is being moved.
        ref_sess_ref_stack_path : str or pathlib.Path
            Path of the reference session's reference stack, the target of the registration.
        plane_depths : tuple of numpy.ndarray, optional
            The depth below the brain surface of every plane of this session's stack and of the
            reference session's, as from `get_plane_depths_below_surface`. The planes are paired
            by these depths; without them, plane z of one stack is paired with plane z of the
            other.
        display : bool
            If True, build the registration delta animation and the keypoint plot.
        save_plots : bool
            If True, write those plots to the session's alf folder. Requires `display`.
        save_transform : bool
            If True, write the transform parameters and their quality metric to a json file
            in the session's alf folder.

        Returns
        -------
        skimage.transform.ProjectiveTransform
            Transform mapping coordinates of this session's stack onto the reference session's.
            The identity, with a warning, where the registration fails or makes the match of
            the paired planes worse.
        """
        # TODO refactor, and settle on where the transform output should be stored
        _logger.info(
            "Registering reference stack %s onto reference session's %s",
            ref_stack_path,
            ref_sess_ref_stack_path,
        )

        # load the stacks of this session and of the reference session
        img_data = {}
        for key, path in zip(
            ["stack", "target_stack"],
            [ref_stack_path, ref_sess_ref_stack_path],
        ):
            # swap Y and X to bring both stacks into the same convention
            img_data[key] = np.swapaxes(tifffile.imread(path), 1, 2)
            # img_data[key] = preprocess_vasculature(img_data[key]).astype("int16")

        # from here on, plane z of one stack shows the same depth as plane z of the other
        if plane_depths is not None:
            depths, ref_depths = plane_depths
            img_data["stack"], img_data["target_stack"] = pair_planes_by_depth(
                img_data["stack"], depths, img_data["target_stack"], ref_depths
            )
            _logger.info(
                "paired %d of %d planes by their depth below the brain surface: this session's "
                "stack spans %.0f to %.0f µm, the reference session's %.0f to %.0f µm",
                len(img_data["stack"]),
                len(depths),
                depths[0],
                depths[-1],
                ref_depths[0],
                ref_depths[-1],
            )

        # find and apply transform
        try:
            ref_transform, reg_details = register_stacks(
                img_data["stack"],
                img_data["target_stack"],
                transform_type="euclidean",
                return_details=True,
            )
        except StackRegistrationError as e:
            _logger.warning(
                "the reference stack registration failed, so no lateral correction is applied: %s",
                e,
            )
            return EuclideanTransform()
        # NB: 'affine' is worse overall, but better when registering a single plane

        img_data["aligned"] = apply_transform(img_data["stack"], ref_transform)

        # score the transform by the normalized cross-correlation of the paired planes, before
        # and after, both within the pixels the warped stack has data in
        mask = np.broadcast_to(
            overlap_mask(img_data["stack"].shape[1:], ref_transform), img_data["stack"].shape
        )
        ncc_before = evaluate(img_data["stack"], img_data["target_stack"], mask).mean()
        ncc_after = evaluate(img_data["aligned"], img_data["target_stack"], mask).mean()
        applied = ncc_after >= ncc_before
        _logger.info(
            "reference stack registration: translation %s px, rotation %.4f rad from %d of %d "
            "keypoint matches; ncc of the %d paired planes %.4f before, %.4f after",
            ref_transform.translation,
            ref_transform.rotation,
            reg_details["inliers"].sum(),
            len(reg_details["inliers"]),
            len(img_data["stack"]),
            ncc_before,
            ncc_after,
        )
        if not applied:
            _logger.warning(
                "the reference stack registration makes the match worse (ncc %.4f before, "
                "%.4f after), so no lateral correction is applied",
                ncc_before,
                ncc_after,
            )

        params = {
            "translation": ref_transform.translation,
            "rotation": ref_transform.rotation,
            "quality_ncc": ncc_after,
            "quality_ncc_before": ncc_before,
            "applied": bool(applied),
            "warp_matrix": np.array(ref_transform),
            "method": "orb_robust",
        }

        # plot the before/after delta of the registration
        if display:
            # TODO find a different place and a different namespace for this plot
            save_path = (
                self.session_path / "alf" / "_gr_reference_stack_registration.gif"
                if save_plots
                else None
            )

            # FIXME this plane is almost certainly dataset specific and should be inferred,
            # for example from the plane of peak brightness
            z = 8
            anim = inspect_registration_delta(
                img_data["stack"],
                img_data["target_stack"],
                img_data["aligned"],
                z=z,
                save_path=save_path,
                frames_per_second=1,  # 1s per frame in the saved gif
            )

        # plot the keypoint matches that the transform was fit on
        if display:
            # TODO find a different place and a different namespace for this plot
            save_path = (
                self.session_path / "alf" / "_gr_registration_keypoints.png"
                if save_plots
                else None
            )

            plot_keypoints(
                img_data,
                reg_details,
                z,
                save_path=save_path,
            )

        # save transform to json
        if save_transform:
            params = params.copy()
            # TODO find a better namespace and place for this dataset
            save_path = self.session_path / "alf" / "_gr_registration_keypoints.json"
            # cast numpy types to their python equivalents for json serialization
            for k, v in params.items():
                if isinstance(v, np.ndarray):
                    params[k] = v.tolist()
                elif isinstance(v, (np.float32, np.float64)):
                    params[k] = float(v)
                else:
                    params[k] = v

            with open(save_path, "w") as fp:
                json.dump(params, fp, indent=4)

        # the output signature might still change
        return ref_transform if applied else EuclideanTransform()

    def get_fov_map(self, raw_imaging_meta: dict) -> pd.DataFrame:
        """Map this session's FOVs onto the ScanImage Roi and slice each was imaged at.

        Parameters
        ----------
        raw_imaging_meta : dict
            Contents of `_ibl_rawImagingData.meta.json`.

        Returns
        -------
        pandas.DataFrame
            One row per FOV, in the order of the IBL FOV numbering, with the columns "index"
            (image id), "z" (raw ScanImage z in µm), "uuid" (ScanImage Roi uuid) and
            "fov_name" (e.g. 'FOV_00').
        """
        fov_map = get_image_map(raw_imaging_meta["rawScanImageMeta"])
        fov_map["fov_name"] = [f"FOV_{i:02}" for i in fov_map["index"]]
        return fov_map

    def update_metadata_locations(
        self,
        meta: dict,
        mean_images_mlapdv: dict[str, np.ndarray],
        mean_images_ids: dict[str, np.ndarray],
    ) -> None:
        """Add this run's FOV corner and center locations to the raw imaging metadata.

        Modifies `meta` in place, adding to each of its FOVs the MLAPDV coordinates and the
        Allen atlas brain location IDs of that FOV's four corners and its center. Both are
        filed under the current provenance, so that a HISTOLOGY and an ESTIMATE run can put
        their locations side by side in one file rather than overwriting one another.

        This is what `register_fovs` reads the FOV corners off, and what the caller writes back
        to `_ibl_rawImagingData.meta.json`.

        Parameters
        ----------
        meta : dict
            Contents of `_ibl_rawImagingData.meta.json`. Modified in place; nothing is
            returned, as the caller already holds the dict that is updated.
        mean_images_mlapdv : dict of str to numpy.ndarray
            Per FOV UUID, the (ml, ap, dv) coordinates in μm of every pixel of that FOV's mean
            image, with shape (h, w, 3).
        mean_images_ids : dict of str to numpy.ndarray
            Per FOV UUID, the Allen atlas brain location ID of every pixel of that FOV's mean
            image, with shape (h, w).

        Raises
        ------
        ValueError
            If a FOV UUID is not found in the metadata, or is found more than once.
        """
        provenance = self.provenance.name.lower()
        fov_map = self.get_fov_map(meta)
        for fov_name, mlapdv in mean_images_mlapdv.items():
            ids = mean_images_ids[fov_name]

            # not pretty but should be robust
            ix = fov_map.set_index("fov_name").loc[fov_name, "index"]
            fov = meta["FOV"][ix]

            # the locations go under the current provenance, so their dict has to exist first.
            # `setdefault` keeps a rerun additive: assigning `{}` would drop the other
            # provenance's entries, which come back from disk with the metadata every run.
            fov.setdefault("MLAPDV", {})
            fov.setdefault("brainLocationIds", {})

            # NB: indexed as two scalars rather than by an unpacked tuple, as the latter is
            # syntax this project's minimum python, 3.10, does not have
            center_row = round(mlapdv.shape[0] / 2) - 1
            center_column = round(mlapdv.shape[1] / 2) - 1
            fov["MLAPDV"][provenance] = {
                "topLeft": mlapdv[0, 0, :].tolist(),
                "topRight": mlapdv[0, -1, :].tolist(),
                "bottomLeft": mlapdv[-1, 0, :].tolist(),
                "bottomRight": mlapdv[-1, -1, :].tolist(),
                "center": mlapdv[center_row, center_column, :].tolist(),
            }
            fov["brainLocationIds"][provenance] = {
                "topLeft": int(ids[0, 0]),
                "topRight": int(ids[0, -1]),
                "bottomLeft": int(ids[-1, 0]),
                "bottomRight": int(ids[-1, -1]),
                "center": int(ids[center_row, center_column]),
            }
            _logger.debug("%s: %s locations added to the metadata", fov_name, provenance)

    #
    # ########  #### ########  ######## ##       #### ##    ## ########
    # ##     ##  ##  ##     ## ##       ##        ##  ###   ## ##
    # ##     ##  ##  ##     ## ##       ##        ##  ####  ## ##
    # ########   ##  ########  ######   ##        ##  ## ## ## ######
    # ##         ##  ##        ##       ##        ##  ##  #### ##
    # ##         ##  ##        ##       ##        ##  ##   ### ##
    # ##        #### ##        ######## ######## #### ##    ## ########
    #

    def infer_possible_corrections(self) -> dict[str, bool]:
        """Work out which of the alignment's corrections this session's data supports.

        Each correction needs its own inputs, and an input that cannot be read, or that reads
        back unusable, rules its correction out. The histology and the lateral correction go
        together: the lateral correction carries this session's pixels onto the reference
        session's image, which only the histology maps. What comes back is exactly what
        `align_FOVs` takes, so that it can assume its inputs are there rather than checking
        again.

        Returns
        -------
        dict of str to bool
            Whether `align_FOVs` can run with `use_histology`, `histology_3d`,
            `lateral_correct` and `tilt_correct`. `histology_3d` is always False for now.
        """
        _logger.info("Inferring possible corrections for %s", self.session_path)
        # the 3D histology lookup through ibl-brain-transforms is not wired up yet, so it stays off
        corrections = {
            "use_histology": False,
            "histology_3d": False,
            "lateral_correct": False,
            "tilt_correct": False,
        }

        # the tilt is corrected against the brain surface, so its points are all it takes,
        # unless a depth given to the task replaces them, or they were picked on planes of no
        # known depth. Whether they are valid is not asked here: points that are there but
        # invalid make align_FOVs raise, rather than turn into a session without points
        corrections["tilt_correct"] = (
            self.depth_below_surface_um is None
            and self.data_loader.brain_surface_points.available()
            and self._reference_stack_has_depths(
                self.session_path, self.data_loader, "its brain surface points are not used"
            )
        )
        _logger.debug("tilt correction usable: %s", corrections["tilt_correct"])

        if self.reference_data_loader is None:
            _logger.warning(
                "no reference session given: neither histology nor lateral correction is possible"
            )
            return corrections

        # the loaders only report on local files, so the transfers are attempted first
        for ensure_local in (
            self.ensure_local_reference_session_reference_stack,
            self.ensure_local_reference_session_histology,
        ):
            try:
                ensure_local()
            except MISSING_DATA_ERRORS as e:
                _logger.warning("%s: %s: %s", ensure_local.__name__, type(e).__name__, e)

        # both stacks are registered onto one another, so they have to be usable, their planes
        # of one shape and of known depth; their plane counts may differ, as the planes are
        # paired by depth.
        # The shapes are read off the tif headers rather than by loading the pixels
        session_stack = self.data_loader.reference_stack
        reference_stack = self.reference_data_loader.reference_stack
        stacks_register = False
        if session_stack.usable() and reference_stack.usable():
            shapes = (session_stack.shape(), reference_stack.shape())
            stacks_register = shapes[0][1:] == shapes[1][1:]
            _logger.debug("reference stack shapes: this session %s, reference session %s", *shapes)
            if not stacks_register:
                _logger.warning(
                    "no lateral correction: the planes of this session's reference stack %s "
                    "differ in shape from the reference session's %s",
                    *shapes,
                )
        # planes of no known depth can be paired neither by depth nor by index; the reference
        # session is not registered onto itself, see align_FOVs
        if stacks_register and not self.is_reference_session:
            stacks_register = all(
                self._reference_stack_has_depths(session_path, loader, "no lateral correction")
                for session_path, loader in (
                    (self.session_path, self.data_loader),
                    (self.ref_session_path, self.reference_data_loader),
                )
            )

        # the histology is a map of the reference session's reference image, so this session's
        # pixels have to be carried over onto it first, and the lateral correction is only of
        # use for that; for the reference session itself the correction is the identity
        histology_usable = self.reference_data_loader.histology.usable()
        _logger.debug("reference session histology usable: %s", histology_usable)
        corrections["use_histology"] = histology_usable and stacks_register
        corrections["lateral_correct"] = corrections["use_histology"]
        if histology_usable and not stacks_register:
            _logger.warning(
                "the reference session's histology is not used without the lateral correction: "
                "the FOVs of %s are placed by their geometry alone",
                self.session_path,
            )
        elif stacks_register and not histology_usable:
            _logger.info(
                "no lateral correction without the histology: the FOVs of %s are placed by their "
                "geometry alone",
                self.session_path,
            )

        for correction, possible in corrections.items():
            if not possible:
                _logger.info("%s is not possible for %s", correction, self.session_path)
        _logger.info("Corrections resolved for %s: %s", self.session_path, corrections)
        return corrections

    def align_FOVs(
        self,
        use_histology: bool = True,
        histology_3d: bool = False,
        lateral_correct: bool = True,
        tilt_correct: bool = True,
        debug: bool = False,  # debug flag: just downsample
    ) -> dict[str, dict[str, np.ndarray]]:
        """Assign MLAPDV atlas coordinates to this session's imaging-plane pixels.

        Every correction switched on here is taken to have its inputs in place; deciding which
        of them this session's data supports is `infer_possible_corrections`'s job, and calling
        with a correction whose inputs are absent will fail rather than fall back.

        It only computes: nothing is written to disk or to Alyx.

        Parameters
        ----------
        use_histology : bool
            If True, look up atlas ML/AP coordinates via the reference session's histology.
            If False, project onto the atlas surface along the brain normal instead, which
            assumes the optical axis and the brain normal to be aligned. Either way, depth
            below the surface is resolved separately: from the brain surface points, or as
            `depth_below_surface_um` if the task was given one.
        histology_3d : bool
            If True, keep all three coordinates of each pixel's histology surface point, step
            it into the brain along the optical axis inside the subject's histology sample, and
            map it back to the atlas through ibl-brain-transforms (see
            `mpci.alignment.histology`), instead of the 2D histology lookup. Needs
            `use_histology` and `tilt_correct`.
        lateral_correct : bool
            If True, correct for the session-to-session lateral shift by registering this
            session's reference stack onto the reference session's. Needs `use_histology`: the
            correction carries the pixels onto the reference session's reference image, which
            only the histology maps.
        tilt_correct : bool
            If True, correct the apparent x/y/z shifts that the tilt between the imaging plane
            and the brain surface causes, which gives each pixel its own depth below the
            surface. Needs the brain surface points, so it cannot be combined with
            `depth_below_surface_um`. If False, each FOV keeps one depth.
        debug : bool
            If True, project a coarse pixel grid of the same extent, see `coarsen_image`.

        Returns
        -------
        plane2brain.projections.Projection
            The projection, whose `coordinates` hold one (n, 3) array per FOV index under
            'on_surface' and 'in_brain', in atlas µm. With `histology_3d`, 'in_sample' holds the
            stepped points in histology sample voxels (ml, dv, ap), not atlas µm. Pixels without
            histology are NaN.

        Raises
        ------
        ValueError
            If `histology_3d` is set without `use_histology` or without `tilt_correct`; if
            `lateral_correct` is set without `use_histology`; if `tilt_correct` is set while the
            task was given `depth_below_surface_um`; if the task was given no depth and the
            session has no brain surface points; if its points are invalid; or if the planes of
            a reference stack that is used have no known depth (see `check_reference_stack`).
        """
        if histology_3d and not use_histology:
            raise ValueError("histology_3d needs use_histology")
        if histology_3d and not tilt_correct:
            raise ValueError("histology_3d needs tilt_correct, for the surface normal and depth")
        if lateral_correct and not use_histology:
            raise ValueError(
                "lateral_correct needs use_histology: it carries the pixels onto the reference "
                "session's reference image, which only the histology maps"
            )
        if tilt_correct and self.depth_below_surface_um is not None:
            raise ValueError(
                "tilt_correct needs the brain surface points, which depth_below_surface_um "
                "replaces"
            )
        _logger.info(
            "Aligning FOVs for %s (use_histology=%s, lateral_correct=%s, tilt_correct=%s, "
            "debug=%s)",
            self.session_path,
            use_histology,
            lateral_correct,
            tilt_correct,
            debug,
        )
        raw_imaging_meta = self.data_loader.raw_imaging_metadata.load()

        atlas = ProjectionAtlas(res_um=self.projection_atlas_resolution, **PROJECTION_ATLAS_MESH)

        # establish a mapping between index, fov_name, roi_uuid
        # and depth (as read from the scanimage metadata)
        fov_map = self.get_fov_map(raw_imaging_meta)

        # creating the "images" - plane2brain container objects
        # that link geometry to FOV
        images = create_images_from_scanimage_meta(
            raw_imaging_meta["rawScanImageMeta"],
            dims=IBL_MESOSCOPE_DEFINITIONS["scanimage_dimensions"],
        )
        # debug runs project a coarse grid that spans the same extent as the full image
        if debug:
            images = [self.coarsen_image(image) for image in images]
            _logger.debug("debug run: coarsened images to %s px", images[0].size_px.tolist())

        # the reference stack and its metadata anchor every path below, whichever corrections
        # are switched on, so they are inputs rather than optional extras
        ref_img_stack = self.data_loader.reference_stack.load()
        ref_img_meta = self.data_loader.reference_stack_metadata.load()
        _logger.debug("loaded reference stack with shape %s", ref_img_stack.shape)

        # the uncorrected reference image, i.e. before any tilt or lateral-shift correction; the
        # stack is stored on disk as (dv, ml, ap), so a plane's shape is its size in pixels
        ref_image = reference_image_tools.create_reference_image(
            ref_img_meta["rawScanImageMeta"],
            np.array(ref_img_stack[0].shape),
            dims=IBL_MESOSCOPE_DEFINITIONS["scanimage_dimensions"],
        )

        # the depth below the surface: given to the task, or measured against the brain surface
        # fitted to the points picked on the reference stack. Without either it is undefined
        surface_points = self.data_loader.brain_surface_points
        if self.depth_below_surface_um is not None:
            if surface_points.available():
                _logger.warning(
                    "every FOV of %s is placed %s µm below the surface as given, rather than "
                    "at the depth measured against its brain surface points",
                    self.session_path,
                    self.depth_below_surface_um,
                )
            else:
                _logger.info(
                    "every FOV of %s is placed %s µm below the surface as given",
                    self.session_path,
                    self.depth_below_surface_um,
                )
            fov_map["depth_below_surface"] = float(self.depth_below_surface_um)
        else:
            if not surface_points.available():
                raise ValueError(
                    f"no brain surface points for {self.session_path}, so the depth below the "
                    "surface is undefined: pick the points in the GUI, or give the task "
                    "depth_below_surface_um"
                )
            # points that are there but invalid raise here
            brain_surface_points = surface_points.load()
            surface_points.validate(brain_surface_points)
            # points picked on planes of no known depth give no surface
            try:
                self.check_reference_stack(self.session_path, self.data_loader)
            except ValueError as e:
                raise ValueError(
                    f"{e}; until then, its brain surface points can't be used: give the task "
                    "depth_below_surface_um"
                ) from e
            # this normal is expressed in the coordinate system of the reference stack
            p_surface, n_surface, dv_avg = brain_surface.get_brain_surface_normal(
                brain_surface_points,
                ref_img_meta=ref_img_meta,
                coordinate_systems_ref=ref_image.coordinate_systems,
            )
            # dv_avg is negated stack z, while the FOVs' z is raw ScanImage z, which grows with
            # depth: their sum is the depth below the (level) surface, positive below it
            fov_map["depth_below_surface"] = fov_map["z"] + dv_avg

        # additionally set this depth to the image objects
        # for convenient use in projections later
        for i, row in fov_map.iterrows():
            images[row["index"]].depth_below_surface = row["depth_below_surface"]

        if tilt_correct:
            _logger.info("Applying tilt correction from brain surface points")
            # correct each image for the tilt between the brain surface and the optical axis,
            # which shifts its pixels in x/y and refines their depth below the surface
            for _, row in fov_map.iterrows():
                image = images[row["index"]]
                um_global = image.coordinate_systems.transform(
                    image.pixel_indices, "pixel", "um_global"
                )
                # the surface plane lives in dv, which is negated raw z: the image is placed at
                # its own dv, not at its depth below the surface
                um_corrected, depth_below_surface = projections.correct_coords_for_tilt_2d(
                    um_global, -row["z"], p_surface, n_surface
                )
                image.depth_below_surface = depth_below_surface
                image.coordinates["um_corrected"] = um_corrected

        if lateral_correct:
            if self.is_reference_session:
                # the reference session's pixels already are in the reference frame: registering
                # its stack onto itself would only add an estimation error
                _logger.info("This is the reference session: no lateral correction needed")
                ref_transform = EuclideanTransform()
            else:
                _logger.info("Applying lateral correction by registering reference stacks")
                # a stack whose planes have no known depth can't be registered, neither by depth
                # nor by index; checked here, as without points or with a given depth no z is read
                self.check_reference_stack(self.session_path, self.data_loader)
                self.check_reference_stack(self.ref_session_path, self.reference_data_loader)
                # get the transform for session to session correction
                ref_transform = self.register_reference_stacks(
                    self.data_loader.reference_stack.path(),
                    self.ensure_local_reference_session_reference_stack(),
                    plane_depths=self.get_plane_depths_below_surface(),
                )

        if use_histology:
            _logger.info(
                "Looking up atlas coordinates via reference session histology (sigma=%s)",
                self.interpolation_sigma,
            )
            ref_img_histo_mlapdv, _ = self.load_histology_mlapdv()
            if histology_3d:
                # imported here, as the 3D path needs the optional ibl-brain-transforms
                from mpci.alignment import histology

                histo_interp_fn = histology.interpolate_histology_3d(
                    ref_img_histo_mlapdv, sigma=self.interpolation_sigma
                )
                transform_folder = self.ensure_local_reference_session_histology_transform()
                histology_transform = self.reference_data_loader.histology_transform.load()
            else:
                histo_interp_fn = self.interpolate_histology(
                    ref_img_histo_mlapdv, sigma=self.interpolation_sigma
                )
        else:
            _logger.info("Projecting onto atlas surface along the brain normal (no histology)")

        # setting up the projection instance

        # define the orientation and anchor point, add images
        microscope_orientation = Orientation(
            rotation_degrees=IBL_MESOSCOPE_DEFINITIONS["scanner_orientation"]["rotation"],
            invert_axis=IBL_MESOSCOPE_DEFINITIONS["scanner_orientation"]["invert_axis"],
        )
        # the center of the craniotomy: where the reference session's histology puts it, or
        # without histology the surgical target from the metadata
        if use_histology:
            center_mlap = self.get_craniotomy_center(ref_img_histo_mlapdv)
        else:
            center_mlap = reference_image_tools.load_reference_points_from_meta(ref_img_meta)[
                "mlap"
            ]
        center_mlapdv = atlas.get_dv_for_mlap(center_mlap[np.newaxis, :])[0]
        # and get the brain normal
        brain_normal = atlas.get_plane_at_point_mlap(*center_mlapdv[:-1]).normal

        # on a per session basis, the user marks the center of the craniotomy center
        # in scanimage with a circle (in the reference image)
        craniotomy_center_um = get_circle_offset(
            ref_img_meta["rawScanImageMeta"],
            dims=IBL_MESOSCOPE_DEFINITIONS["scanimage_dimensions"],
        )

        # combining this gives the anchor point where the plane sits in space
        anchor = Anchor(center_mlapdv, "um_global", craniotomy_center_um)
        imaging_plane = Plane(center_mlapdv, brain_normal)
        imaging_plane.add_images(
            images,
            orientation=microscope_orientation,
            anchor=anchor,
        )

        projection = Projection(atlas, imaging_plane)

        if histology_3d:
            # one optical axis per session, from the tilt of the labeled surface, in sample
            # voxels per µm of depth
            optical_axis = histology.optical_axis_in_atlas(
                n_surface, brain_normal, imaging_plane.coordinate_systems_3d
            )
            axis_sample = histology.axis_in_sample(
                optical_axis,
                transform_folder / HISTOLOGY_TRANSFORM_FILENAMES[0],
                self.histology_atlas,
                center_mlapdv,
            )
            projection.coordinates["in_sample"] = {}

        # iterate and project
        for _, row in fov_map.iterrows():
            image_ix = row["index"]
            image = images[image_ix]
            # the 3D path steps along the optical axis, which carries the tilt itself, so it
            # takes the pixels where they are
            if tilt_correct and not histology_3d:
                # use the tilt-corrected um coordinates to transform back to reference-image px
                px = ref_image.coordinate_systems.transform(
                    image.coordinates["um_corrected"], "um_global", "pixel"
                )
            else:
                # otherwise, convert the pixle indices directly to (fractional) reference-image px
                # px = image.coordinates["pixel"]
                # should be the same thing as
                px = image.pixel_indices
                coords_um_global = image.coordinate_systems.transform(px, "pixel", "um_global")
                px = ref_image.coordinate_systems.transform(coords_um_global, "um_global", "pixel")

            # apply session to session correction
            # (that is defined in pixel space)
            if lateral_correct:
                px = ref_transform(px)

            # histo lookup
            if use_histology:
                if not histology_3d:
                    mlap_interp = histo_interp_fn(px)
                    # pixels on missing histology have no surface point, and stay NaN
                    valid = ~np.isnan(mlap_interp).any(axis=1)
                    depths = np.broadcast_to(image.depth_below_surface, len(px))[valid]
                    on_surface = np.full((len(px), 3), np.nan)
                    in_brain = np.full((len(px), 3), np.nan)
                    # find point on surface
                    on_surface[valid] = atlas.get_dv_for_mlap(mlap_interp[valid])
                    # and project down into the brain
                    in_brain[valid] = project_down_from_surface(on_surface[valid], atlas, depths)
                else:
                    on_surface = histo_interp_fn(px)
                    in_sample, in_brain = histology.step_through_sample(
                        on_surface,
                        image.depth_below_surface,
                        axis_sample,
                        histology_transform,
                        self.histology_atlas,
                    )
                    projection.coordinates["in_sample"][image_ix] = in_sample
            else:
                # if no histology is present - project based on geometry
                um_global = ref_image.coordinate_systems.transform(px, "pixel", "um_global")
                on_plane = imaging_plane.coordinate_systems_3d.transform(
                    np.column_stack([um_global, np.zeros(len(um_global))]), "um_global", "mlapdv"
                )

                on_surface = project_onto_surface(
                    on_plane,
                    atlas,
                    brain_normal,
                )
                # and project down into the brain
                in_brain = project_down_from_surface(
                    on_surface,
                    atlas,
                    image.depth_below_surface,
                )

            # storing the results
            projection.coordinates["on_surface"][image_ix] = on_surface
            projection.coordinates["in_brain"][image_ix] = in_brain

        _logger.info("Finished aligning %d FOV(s) for %s", fov_map.shape[0], self.session_path)
        return projection

    #
    #  #######  ##     ## ######## ########  ##     ## ########
    # ##     ## ##     ##    ##    ##     ## ##     ##    ##
    # ##     ## ##     ##    ##    ##     ## ##     ##    ##
    # ##     ## ##     ##    ##    ########  ##     ##    ##
    # ##     ## ##     ##    ##    ##        ##     ##    ##
    # ##     ## ##     ##    ##    ##        ##     ##    ##
    #  #######   #######     ##    ##         #######     ##
    #

    def write_craniotomy_center(self, ref_image_meta: dict, center_mlap: np.ndarray) -> Path:
        """Record the craniotomy center in this session's reference stack metadata.

        It is stored as `centerMM.ML_resolved` and `centerMM.AP_resolved`, in mm. Nothing in
        this task reads it back. The file it overwrites is backed up first when `backup` is
        set.

        Parameters
        ----------
        ref_image_meta : dict
            Contents of this session's `referenceImage.meta.json`, updated in place.
        center_mlap : numpy.ndarray
            The (ml, ap) coordinates in μm of the craniotomy center, from
            `get_craniotomy_center`.

        Returns
        -------
        pathlib.Path
            The metadata file written.
        """
        ref_image_meta["centerMM"]["ML_resolved"] = float(center_mlap[0] / 1e3)
        ref_image_meta["centerMM"]["AP_resolved"] = float(center_mlap[1] / 1e3)
        meta_path = self.data_loader.reference_stack_metadata.path()
        if meta_path.exists() and self.backup:
            self.backup_file(meta_path)
        with open(meta_path, "w") as f:
            json.dump(ref_image_meta, f)
        _logger.info("wrote the craniotomy center to %s", meta_path)
        return meta_path

    #
    #    ###    ##       ##    ## ##     ##
    #   ## ##   ##        ##  ##   ##   ##
    #  ##   ##  ##         ####     ## ##
    # ##     ## ##          ##       ###
    # ######### ##          ##      ## ##
    # ##     ## ##          ##     ##   ##
    # ##     ## ########    ##    ##     ##
    #

    def register_subject_craniotomy(
        self, ref_image_meta: dict, center_mlap: np.ndarray, brain_normal: np.ndarray
    ) -> dict:
        """Record the subject's craniotomy in its subject JSON on Alyx.

        One write, merged into the subject's `craniotomy_00`, which is created if the subject has
        none yet:
        - `center`: the planned target, [ML, AP] in mm, from the craniotomy surgery's JSON, where
          `update_craniotomy.py` records it;
        - `center_resolved`: where the reference session's histology puts the craniotomy center,
          [ML, AP] in mm;
        - `surface_normal_unit_vector`: the atlas brain normal at that center.

        Only a HISTOLOGY run of the reference session calls this, so the center and the normal
        come from the same histology. A target in the reference stack metadata that differs from
        the surgery's is logged as a warning.

        Parameters
        ----------
        ref_image_meta : dict
            This session's reference stack metadata, whose `centerMM` holds the target the rig
            recorded.
        center_mlap : numpy.ndarray
            The (ml, ap) coordinates in μm of the craniotomy center, from
            `get_craniotomy_center`.
        brain_normal : numpy.ndarray
            Unit normal of the atlas surface at that center, shape (3,).

        Returns
        -------
        dict
            The updated subject JSON.

        Raises
        ------
        NotImplementedError
            If the subject has more than one craniotomy.
        ValueError
            If the subject's craniotomy surgery records no `craniotomy_00` target.
        """
        subject = self.session_path.subject
        subject_json = self.one.alyx.rest("subjects", "read", id=subject)["json"] or {}
        if sum(str(k).startswith("craniotomy_") for k in subject_json) > 1:
            raise NotImplementedError("Multiple craniotomies found")

        surgeries = self.one.alyx.rest(
            "surgeries", "list", subject=subject, procedure="craniotomy"
        )
        target = next(
            (
                surgery["json"]["craniotomy_00"]["center"]
                for surgery in surgeries
                if "craniotomy_00" in (surgery["json"] or {})
            ),
            None,
        )
        if target is None:
            raise ValueError(f"no craniotomy_00 target in the craniotomy surgery of {subject}")
        recorded = (ref_image_meta["centerMM"]["ML"], ref_image_meta["centerMM"]["AP"])
        if not np.allclose(recorded, target):
            _logger.warning(
                "the reference stack metadata of %s records the craniotomy target %s, but the "
                "craniotomy surgery %s",
                self.session_path,
                recorded,
                tuple(target),
            )

        # json_field_update replaces whole top level keys, so the entry is sent complete
        entry = {
            **subject_json.get("craniotomy_00", {}),
            "center": [float(value) for value in target],
            "center_resolved": np.round(center_mlap / 1e3, 3).tolist(),
            "surface_normal_unit_vector": [float(value) for value in brain_normal],
        }
        _logger.info("Updating the craniotomy in the subject JSON of %s", subject)
        return self.one.alyx.json_field_update("subjects", subject, data={"craniotomy_00": entry})

    def delete_registered_fovs(self):
        """Delete this session's FOVs of the current provenance from Alyx.

        Requires `self.provenance` to have been set, as `_run` does.
        """
        present_fovs = self.one.alyx.rest(
            "fields-of-view",
            "list",
            session=self.eid,
            imaging_type="mesoscope",
            django=[f"provenance__{self.provenance}"],  # TODO figure out how this has to look like
        )
        for fov in present_fovs:
            self.one.alyx.rest("fields-of-view", "delete", fov["id"])  # TODO verify

    def register_fovs(
        self, meta: dict, provenance: Provenance, check_integrity: bool = True
    ) -> list[dict]:
        """Create FOV on Alyx.

        Assumes field of view recorded perpendicular to objective.
        Assumes field of view is plane (negligible volume).

        When `register_data` is not set nothing is sent to Alyx: the payloads are printed and
        returned instead, with locally generated image stack UUIDs.

        Required Alyx fixtures:
            - experiments.ImagingType(name='mesoscope')
            - experiments.CoordinateSystem(name='IBL-Allen')

        Parameters
        ----------
        meta : dict
            The raw imaging meta data from _ibl_rawImagingData.meta.json.
        provenance : Provenance
            The provenance of the FOV location.
        check_integrity : bool
            Whether to check that the number of FOVs in Alyx matches the number in the meta data.
            A previous issue with multidepth recordings caused more FOVs to be registered than
            expected.
            This check marks extraneous FOVs in Alyx with a data integrity error timestamp
            in the JSON field. Only runs when `register_data` is set.

        Returns
        -------
        list of dict
            A list of registered field of view entries from Alyx.

        Raises
        ------
        ValueError
            If a corner of any FOV has no location (NaN), checked before anything is sent.
        """
        # a FOV's location on Alyx needs all four corners. A corner whose pixel the histology
        # doesn't cover is NaN, which Alyx would only refuse after the FOVs were created, so all
        # corners are checked before the first request
        corners = ("topLeft", "topRight", "bottomLeft", "bottomRight")
        missing = {}
        for i, fov in enumerate(meta.get("FOV", [])):
            location = fov["MLAPDV"][provenance.name.lower()]
            nan_corners = [c for c in corners if not np.all(np.isfinite(location[c]))]
            if nan_corners:
                missing[f"FOV_{i:02}"] = nan_corners
        if missing:
            listing = "; ".join(f"{name}: {', '.join(cs)}" for name, cs in missing.items())
            raise ValueError(
                f"cannot register the FOVs of {self.session_path}: these corners have no "
                f"{provenance.name} location ({listing}). Their coordinates are NaN, typically "
                "because their pixels lie where the reference session's histology has no value, "
                "and Alyx needs all four corners of a FOV. Nothing was sent to Alyx."
            )

        alyx_fovs = []
        # Count the number of slices per stack ID: only register stacks that contain more than one
        # slice.
        slice_counts = Counter(f["roiUUID"] for f in meta.get("FOV", []))
        # Create a new stack in Alyx for all stacks containing more than one slice.
        # Map of ScanImage ROI UUID to Alyx ImageStack UUID.
        if not self.register_data:
            stack_ids = {i: uuid4() for i in slice_counts if slice_counts[i] > 1}
            session_fields = {"session": self.session_path.as_posix(), "imaging_type": "mesoscope"}
            session_fovs = []
        else:
            stack_ids = {
                i: self.one.alyx.rest("imaging-stack", "create", data={"name": i})["id"]
                for i in slice_counts
                if slice_counts[i] > 1
            }
            session_fields = {"session": self.eid, "imaging_type": "mesoscope"}
            session_fovs = self.one.alyx.rest("fields-of-view", "list", **session_fields)

        for i, fov in enumerate(meta.get("FOV", [])):
            assert set(fov.keys()) >= {"MLAPDV", "nXnYnZ", "roiUUID"}
            # Field of view: a payload of its own, as a dry run returns every one of them
            fov_data = {
                **session_fields,
                "name": f"FOV_{i:02}",
                "stack": stack_ids.get(fov["roiUUID"]),
            }
            if not self.register_data:
                _logger.debug(fov_data)
                fov_data["location"] = []
                alyx_fovs.append(fov_data)
            else:
                # Check if FOV already exists
                if existing := next(
                    (x for x in session_fovs if x["name"] == fov_data["name"]), None
                ):
                    alyx_fovs.append(existing)
                    _logger.debug(f"FOV {fov_data['name']} already exists in Alyx")
                else:
                    alyx_fovs.append(self.one.alyx.rest("fields-of-view", "create", data=fov_data))

            # Field of view location
            data = {
                "field_of_view": alyx_fovs[-1].get("id"),
                "default_provenance": True,
                "coordinate_system": "IBL-Allen",
                "n_xyz": fov["nXnYnZ"],
                "provenance": provenance.name[0],
            }

            # Convert coordinates to 4 x 3 array (n corners by n dimensions)
            # x1 = top left ml, y1 = top left ap, y2 = top right ap, etc.
            d = fov["MLAPDV"][provenance.name.lower()]
            coords = [d[key] for key in ("topLeft", "topRight", "bottomLeft", "bottomRight")]
            coords = np.vstack(coords).T
            data.update({k: arr.tolist() for k, arr in zip("xyz", coords)})

            # Load MLAPDV + brain location ID maps of pixels
            suffix = "" if provenance is Provenance.HISTOLOGY else f"_{provenance.name.lower()}"
            filename = "mpciMeanImage.brainLocationIds_ccf_2017" + suffix + ".npy"
            filepath = self.session_path.joinpath("alf", f"FOV_{i:02}", filename)
            mean_image_ids = alfio.load_file_content(filepath)

            data["brain_region"] = np.unique(mean_image_ids).astype(int).tolist()

            if not self.register_data:
                fov_data["location"].append(data)
            else:
                # Whether to patch or create a new location
                existing = self.one.alyx.rest(
                    "fov-location",
                    "list",
                    field_of_view=data["field_of_view"],
                    provenance=provenance.name,
                )
                if any(existing):
                    _logger.info(f"Patching FOV location for {alyx_fovs[-1]['name']}")
                    loc = self.one.alyx.rest(
                        "fov-location", "partial_update", id=existing[0]["id"], data=data
                    )
                else:
                    loc = self.one.alyx.rest("fov-location", "create", data=data)
                alyx_fovs[-1]["location"].append(loc)

        if check_integrity and self.register_data:
            # Update FOV JSON field for FOVs that do not exist in meta data
            if any(
                extraneous := set(f["id"] for f in session_fovs)
                - set(fov["id"] for fov in alyx_fovs)
            ):
                _logger.warning(f"Found {len(extraneous)} extraneous FOVs in Alyx: {extraneous}")
                datetime_now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
                for id in extraneous:
                    self.one.alyx.json_field_update(
                        "fields-of-view", id, data={"data_integrity_error": datetime_now}
                    )

        return alyx_fovs
