"""Tests for mpci.alignment.task.

Two kinds of test live here, clearly separated:

- Everywhere above `TestIntegration`: happy-path unit tests for each method of
  `MesoscopeFOVAlignment`, against a small synthetic session. The heavy dependencies (the
  atlases, the image registration and the surface projections of plane2brain) are mocked; what
  is tested is this task's own wiring, staging and processing.
- `TestIntegration`, at the end: end-to-end tests against real S3 integration data, exercising
  the real atlases and image registration. They auto-skip when `INTEGRATION_DATA_DIR` is not
  configured.

Reading the session's data is not tested here; that belongs to `MesoscopeLocalDataLoader` and
is covered by `test_loaders`. What this task does with the loaders - deciding provenance from
what they report, and making the reference session's files reachable by them - is.

The metadata fixtures in `fixtures/alignment` are the real files of
`cortexlab/SP058/2024-07-24/001/raw_imaging_data_02`, so the geometry constants below have to
be read from them rather than chosen.
"""

import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np
import tifffile
from one.alf.path import ALFPath
from one.api import ONE
from skimage.transform import EuclideanTransform

# the optional mpci[alignment] extra: without it, these tests are skipped
try:
    import plane2brain  # noqa: F401
except ImportError:
    raise unittest.SkipTest("needs the optional mpci[alignment] extra")

from mpci.alignment import reference_image_tools
from mpci.alignment.stack_registration import StackRegistrationError
from mpci.alignment.task import MesoscopeFOVAlignment
from mpci.alyx.tasks import Provenance
from mpci.loaders.local import HistologyLoader

from mpci.tests import TEST_DB, IntegrationTestCase

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "alignment"
# a synthetic brainregister ARA2sample folder, from the ibl-brain-transforms test fixtures
TRANSFORM_FIXTURE_PATH = FIXTURE_PATH.parent / "histology_transform" / "ARA2sample"
RAW_IMAGING_META_FILE = FIXTURE_PATH / "_ibl_rawImagingData.meta.json"
REFERENCE_META_FILE = FIXTURE_PATH / "referenceImage.meta.json"

# the reference stack tif is not part of the fixtures, but generated to the size the reference
# metadata declares. The real stack holds one plane per entry of hStackManager.zs; to keep the
# fixture small, a shallower stack is written, and the metadata cut to its first z positions,
# as a tif of fewer planes than depths has planes of no known depth.
N_STACK_PLANES = 4

# what a mocked register_stacks reports besides the transform: enough RANSAC inliers
REGISTRATION_DETAILS = {"inliers": np.ones(150, dtype=bool)}


def raw_imaging_metadata() -> dict:
    """Load the raw imaging metadata fixture.

    Returns
    -------
    dict
        Contents of the fixture `_ibl_rawImagingData.meta.json`.
    """
    return json.loads(RAW_IMAGING_META_FILE.read_text(encoding="utf-8"))


def reference_stack_metadata() -> dict:
    """Load the reference stack metadata fixture.

    Returns
    -------
    dict
        Contents of the fixture `referenceImage.meta.json`.
    """
    return json.loads(REFERENCE_META_FILE.read_text(encoding="utf-8"))


# geometry of the fixture session, read from the metadata
FOV_UUIDS = [fov["roiUUID"] for fov in raw_imaging_metadata()["FOV"]]
N_FOV = len(FOV_UUIDS)
N_PX_PER_FOV = raw_imaging_metadata()["rawScanImageMeta"]["Width"]
REF_STACK_SHAPE = (
    N_STACK_PLANES,
    reference_stack_metadata()["rawScanImageMeta"]["Height"],
    reference_stack_metadata()["rawScanImageMeta"]["Width"],
)


def write_session_fixture(session_path: Path, with_points_file: bool = True) -> None:
    """Create a mesoscope session on disk from the metadata fixtures.

    Parameters
    ----------
    session_path : pathlib.Path
        Session folder to populate; created if it does not exist.
    with_points_file : bool
        If True, also write a `referenceImage.points.json` holding the brain surface points of
        the reference metadata, so that both sources of the points agree.
    """
    imaging_path = session_path / "raw_imaging_data_00"
    reference_path = imaging_path / "reference"
    reference_path.mkdir(parents=True, exist_ok=True)

    shutil.copy(RAW_IMAGING_META_FILE, imaging_path / "_ibl_rawImagingData.meta.json")
    reference_meta = reference_stack_metadata()
    stack_manager = reference_meta["scanImageParams"]["hStackManager"]
    stack_manager["zs"] = stack_manager["zs"][:N_STACK_PLANES]
    (reference_path / "referenceImage.meta.json").write_text(json.dumps(reference_meta))
    if with_points_file:
        points = reference_stack_metadata()["points"]
        (reference_path / "referenceImage.points.json").write_text(json.dumps({"points": points}))

    # the stack is stored as (Z, Y, X); the ramp is wrapped to stay within int16
    values = np.arange(np.prod(REF_STACK_SHAPE)) % np.iinfo("int16").max
    stack = values.astype("int16").reshape(REF_STACK_SHAPE)
    tifffile.imwrite(reference_path / "referenceImage.stack.tif", stack, photometric="minisblack")


def histology_mlapdv() -> np.ndarray:
    """Build a synthetic MLAPDV map of the reference session's reference image.

    Returns
    -------
    numpy.ndarray
        Array of the reference image's shape plus an (ml, ap, dv) axis, in μm. The coordinates
        are linear in the pixel indices, so that interpolating them has a predictable outcome.
    """
    rows, columns = np.meshgrid(
        np.arange(REF_STACK_SHAPE[1], dtype=float),
        np.arange(REF_STACK_SHAPE[2], dtype=float),
        indexing="ij",
    )
    return np.dstack([2000.0 + rows * 0.5, -1500.0 - columns * 0.5, np.full_like(rows, -300.0)])


def reference_meta_path(session_path: Path) -> Path:
    """Return the path of a fixture session's reference stack metadata.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`.

    Returns
    -------
    pathlib.Path
        Path of its `referenceImage.meta.json`.
    """
    return session_path / "raw_imaging_data_00" / "reference" / "referenceImage.meta.json"


def place_craniotomy_circle(session_path: Path, pixel: tuple[int, int]) -> None:
    """Move ScanImage's craniotomy circle of a fixture session onto a reference image pixel.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose reference stack metadata is rewritten.
    pixel : tuple of int
        (row, column) of the reference image the circle is centered on.
    """
    path = reference_meta_path(session_path)
    meta = json.loads(path.read_text())
    ref_image = reference_image_tools.create_reference_image(
        meta["rawScanImageMeta"], np.array(REF_STACK_SHAPE[1:]), dims=("Y", "X")
    )
    y, x = ref_image.coordinate_systems.transform(
        np.array([pixel], dtype=float), "pixel", "um_global"
    )[0]
    # ScanImage stores the offset in µm from the scan center, in (X, Y) order
    software = meta["rawScanImageMeta"]["Software"]
    old = "SI.hDisplay.circleOffset = [0 0]"
    assert software.count(old) == 1, "the fixture's circle offset is not where it was"
    meta["rawScanImageMeta"]["Software"] = software.replace(
        old, f"SI.hDisplay.circleOffset = [{float(x)!r} {float(y)!r}]"
    )
    path.write_text(json.dumps(meta))


def remove_surface_points(session_path: Path) -> None:
    """Remove the brain surface points from both of a fixture session's sources.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose points file is deleted and whose
        reference stack metadata loses its points.
    """
    reference_meta_path(session_path).with_name("referenceImage.points.json").unlink()
    path = reference_meta_path(session_path)
    meta = json.loads(path.read_text())
    del meta["points"]
    path.write_text(json.dumps(meta))


def write_reference_stack(session_path: Path, shape: tuple[int, int, int]) -> None:
    """Replace a fixture session's reference stack with an empty one of another shape.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose reference stack is overwritten.
    shape : tuple of int
        The shape of the new stack, (Z, Y, X) as stored on disk.
    """
    tifffile.imwrite(
        reference_meta_path(session_path).with_name("referenceImage.stack.tif"),
        np.zeros(shape, dtype="int16"),
        photometric="minisblack",
    )


def set_stack_zs(session_path: Path, zs: list[float]) -> None:
    """Rewrite the z positions of a fixture session's reference stack planes.

    The fixture session's planes have the first `N_STACK_PLANES` z positions of the real stack.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose reference stack metadata is rewritten.
    zs : list of float
        The z positions, in µm: one per plane, unless the test is about another number.
    """
    path = reference_meta_path(session_path)
    meta = json.loads(path.read_text())
    meta["scanImageParams"]["hStackManager"]["zs"] = zs
    path.write_text(json.dumps(meta))


def set_saved_channels(session_path: Path, channels: list[int]) -> None:
    """Rewrite the channels a fixture session's reference stack saved.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose reference stack metadata is rewritten.
    channels : list of int
        The saved channels; the fixture, like the rig, saves channel 2 alone.
    """
    path = reference_meta_path(session_path)
    meta = json.loads(path.read_text())
    meta["channelSaved"] = channels
    path.write_text(json.dumps(meta))


def drop_cached_center(session_path: Path) -> None:
    """Remove the craniotomy center an earlier run cached in a fixture session's metadata.

    Parameters
    ----------
    session_path : pathlib.Path
        Session written by `write_session_fixture`, whose reference stack metadata is rewritten.
    """
    path = reference_meta_path(session_path)
    meta = json.loads(path.read_text())
    for key in ("ML_resolved", "AP_resolved"):
        del meta["centerMM"][key]
    path.write_text(json.dumps(meta))


def fake_projection() -> mock.Mock:
    """Build a stand-in for the projection `align_FOVs` returns.

    Returns
    -------
    unittest.mock.Mock
        Holds a square image and its 'in_brain' coordinates for every FOV index. Pixel i is at
        (i, i, i), so every corner `_run` reads off is its own flat index.
    """
    n_pixels = N_PX_PER_FOV**2
    in_brain = np.tile(np.arange(n_pixels)[:, None], (1, 3)).astype(float)
    images = [mock.Mock(size_px=np.array([N_PX_PER_FOV, N_PX_PER_FOV])) for _ in range(N_FOV)]
    return mock.Mock(
        plane=mock.Mock(images=images),
        coordinates={"in_brain": {i: in_brain for i in range(N_FOV)}},
    )


# MLAPDV corner coordinates of a FOV in μm, as register_fovs expects them in the metadata
MLAPDV_CORNERS = {
    "topLeft": [2317.2, -1599.8, -535.5],
    "topRight": [2862.7, -1625.2, -748.7],
    "bottomLeft": [2317.3, -2181.4, -466.3],
    "bottomRight": [2862.7, -2206.9, -679.4],
    "center": [2596.1, -1900.5, -588.6],
}


def mock_one() -> mock.MagicMock:
    """Build a mocked online ONE instance.

    Returns
    -------
    unittest.mock.MagicMock
        A mock that reports itself as online and resolves any session path to a fixed eid.
    """
    one = mock.MagicMock()
    one.offline = False
    one.path2eid.return_value = "00000000-0000-0000-0000-000000000000"
    one.alyx.user = "test_user"
    return one


class AlignmentTestCase(unittest.TestCase):
    """Base case providing a synthetic session, a reference session and a mocked ONE."""

    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)

        self.root = Path(tempdir.name)
        subject_path = self.root / "cortexlab" / "Subjects" / "SP000"
        self.session_path = subject_path / "2023-03-03" / "002"
        self.ref_session_path = subject_path / "2023-01-01" / "001"
        for path in (self.session_path, self.ref_session_path):
            write_session_fixture(path, with_points_file=True)
        self.session_path.joinpath("alf").mkdir()

        # the task loads the histology atlas in its constructor, and reading the real volume
        # off disk takes about a second, so every task built here gets a stand-in
        self.atlas = mock.MagicMock()
        self.atlas.res_um = 25
        self.atlas.label.shape = (528, 320, 456)
        atlas_patcher = mock.patch("mpci.alignment.task.MRITorontoAtlas", return_value=self.atlas)
        atlas_patcher.start()
        self.addCleanup(atlas_patcher.stop)

    def make_task(self, one=None, **kwargs) -> MesoscopeFOVAlignment:
        """Instantiate the task on the synthetic session, with signatures expanded.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments overriding the defaults passed to `MesoscopeFOVAlignment`.

        Returns
        -------
        MesoscopeFOVAlignment
            A task with `write_outputs` and `register_data` off, `debug` off, and its
            `input_files`/`output_files` resolved.
        """
        self.one = mock_one() if one is None else one
        kwargs = {
            "reference_session_path": self.ref_session_path,
            "one": self.one,
            "device_collection": "raw_imaging_data_00",
            "write_outputs": False,
            "register_data": False,
            "debug": True,
        } | kwargs
        task = MesoscopeFOVAlignment(self.session_path, **kwargs)
        task.get_signatures()
        return task


class TestSetup(AlignmentTestCase):
    """Tests for construction and the signature of the task."""

    def test_init(self):
        """Test that the constructor resolves the collections of both sessions."""
        task = self.make_task()
        self.assertEqual("raw_imaging_data_00/reference", task.data_loader.reference_collection)
        self.assertEqual(
            "raw_imaging_data_00/reference", task.reference_data_loader.reference_collection
        )
        self.assertEqual(self.ref_session_path, task.ref_session_path)
        self.assertEqual(self.one.path2eid.return_value, task.eid)

    def test_signature(self):
        """Test that the signature names the expected input and output datasets."""
        task = self.make_task()
        expected_inputs = {
            "_ibl_rawImagingData.meta.json",
            "referenceImage.stack.tif",
            "referenceImage.meta.json",
            "referenceImage.points.json",
        }
        actual = set(dataset.identifiers[-1] for dataset in task.signature["input_files"])
        self.assertEqual(expected_inputs, actual)
        expected_outputs = {
            "mpciMeanImage.brainLocationIds*.npy",
            "mpciMeanImage.mlapdv*.npy",
            "_ibl_rawImagingData.meta.json",
            "referenceImage.meta.json",
        }
        actual = set(name for name, _, _ in task.signature["output_files"])
        self.assertEqual(expected_outputs, actual)
        # only a HISTOLOGY run writes the reference stack metadata
        required = {name: required for name, _, required in task.signature["output_files"]}
        self.assertFalse(required["referenceImage.meta.json"])

    def test_output_signature_matches_either_provenance(self):
        """Test that the mean image outputs are found whichever provenance wrote them."""
        task = self.make_task()
        written = {
            "HISTOLOGY": [
                "mpciMeanImage.mlapdv.npy",
                "mpciMeanImage.brainLocationIds_ccf_2017.npy",
            ],
            "ESTIMATE": [
                "mpciMeanImage.mlapdv_estimate.npy",
                "mpciMeanImage.brainLocationIds_ccf_2017_estimate.npy",
            ],
        }
        mean_image_outputs = [
            dataset
            for dataset in task.output_files
            if dataset.identifiers[-1].startswith("mpciMeanImage")
        ]
        self.assertEqual(2, len(mean_image_outputs))
        fov_path = self.session_path / "alf" / "FOV_00"
        for provenance, names in written.items():
            with self.subTest(provenance=provenance):
                shutil.rmtree(fov_path, ignore_errors=True)
                fov_path.mkdir(parents=True)
                for name in names:
                    (fov_path / name).touch()
                # ibllib's own matching, as it checks the outputs
                for dataset in mean_image_outputs:
                    ok, files, _ = dataset.find_files(self.session_path)
                    self.assertTrue(ok)
                    self.assertEqual(1, len(files))

    def test_fail_when_offline(self):
        one = mock_one()
        one.offline = True
        with self.assertRaises(ValueError):
            MesoscopeFOVAlignment(self.session_path, one=one)

    def test_register_data_needs_write_outputs(self):
        """Test that a run that would register without writing is refused when it is built."""
        with self.assertRaisesRegex(ValueError, "write_outputs"):
            self.make_task(register_data=True, write_outputs=False)


class TestStaging(AlignmentTestCase):
    """Tests for making the reference session's files readable by its loader.

    Each `ensure_local_*` has to leave the matching `available()` of `reference_data_loader`
    true, or raise, which is what these tests check.
    """

    def setUp(self) -> None:
        super().setUp()
        self.reference_collection = self.ref_session_path / "raw_imaging_data_00" / "reference"
        self.histology_file = self.reference_collection / "referenceImage.mlapdv.npy"
        self.transform_folder = self.reference_collection / "downsampledStacks_25" / "ARA2sample"

    def make_downloading_task(self, **kwargs) -> MesoscopeFOVAlignment:
        """Build a task whose downloads write the files they name into their target folder.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments overriding the defaults passed to `MesoscopeFOVAlignment`.

        Returns
        -------
        MesoscopeFOVAlignment
            A task of lab 'cortexlab', on the data server 'https://data.server'.
        """
        task = self.make_task(**kwargs)
        task.one.get_details.return_value = {"lab": "cortexlab"}
        task.one.alyx._par.HTTP_DATA_SERVER = "https://data.server"

        def download(url: str, target_dir: Path) -> Path:
            """Stand in for ONE's download: the histology, or a file of the transform."""
            name = url.rsplit("/", 1)[-1]
            if name == "referenceImage.mlapdv.npy":
                path = Path(target_dir, name)
                np.save(path, np.zeros((*REF_STACK_SHAPE[1:], 3), dtype="uint16"))
                return path
            return Path(shutil.copy(TRANSFORM_FIXTURE_PATH / name, target_dir))

        task.one.alyx.download_file.side_effect = download
        return task

    def write_histology_file(self, *args, **kwargs) -> Path:
        """Write the atlas indices where the loader reads them.

        Accepts and ignores any arguments, so that it can stand in for a transfer.

        Returns
        -------
        pathlib.Path
            Path of the file written.
        """
        np.save(self.histology_file, np.zeros((*REF_STACK_SHAPE[1:], 3), dtype="uint16"))
        return self.histology_file

    def assert_no_download_left_over(self) -> None:
        """Assert that no temporary download folder is left in the reference session."""
        leftovers = [p for p in self.reference_collection.rglob(".*") if p.is_dir()]
        self.assertEqual([], leftovers)

    #
    # the histology
    #

    def test_histology_downloaded_over_http(self):
        """Test that a missing histology is downloaded into the reference session."""
        task = self.make_downloading_task()
        self.assertFalse(task.reference_data_loader.histology.available())

        with self.assertLogs("mpci.alignment.task", "INFO") as logs:
            local_file = task.ensure_local_reference_session_histology()

        self.assertEqual(self.histology_file, local_file)
        self.assertTrue(task.reference_data_loader.histology.available())
        (url,) = task.one.alyx.download_file.call_args[0]
        self.assertEqual(
            "https://data.server/histology/cortexlab/SP000/2023-01-01/001/"
            "referenceImage.mlapdv.npy",
            url,
        )
        # it was downloaded into a temporary folder in the reference collection, then moved
        target_dir = task.one.alyx.download_file.call_args[1]["target_dir"]
        self.assertEqual(self.reference_collection, Path(target_dir).parent)
        self.assert_no_download_left_over()
        # the file used is logged with its date and size
        self.assertTrue(any("using" in line and "bytes" in line for line in logs.output))

    def test_histology_already_there_is_not_downloaded(self):
        """Test that a copy in the reference session is used as it is."""
        task = self.make_downloading_task()
        self.write_histology_file()

        self.assertEqual(self.histology_file, task.ensure_local_reference_session_histology())
        task.one.alyx.download_file.assert_not_called()

    def test_histology_clobber_downloads_again(self):
        """Test that `clobber` replaces a copy that is there."""
        task = self.make_downloading_task()
        self.histology_file.write_text("an outdated copy")

        task.ensure_local_reference_session_histology(clobber=True)

        task.one.alyx.download_file.assert_called_once()
        self.assertTrue(task.reference_data_loader.histology.usable())
        self.assert_no_download_left_over()

    def test_histology_missing_on_the_server(self):
        """Test that a 404 means there is no histology, so the run can fall back to ESTIMATE."""
        task = self.make_downloading_task()
        task.one.alyx.download_file.side_effect = HTTPError(
            "https://data.server/histology/...", 404, "Not Found", {}, None
        )

        with self.assertRaises(FileNotFoundError):
            task.ensure_local_reference_session_histology()
        self.assertFalse(self.histology_file.exists())
        self.assert_no_download_left_over()

        # which infer_possible_corrections takes to mean the histology is not possible
        with self.assertLogs("mpci.alignment.task", "WARNING"):
            self.assertFalse(task.infer_possible_corrections()["use_histology"])

    def test_histology_server_errors_are_raised(self):
        """Test that a failure other than a missing file is not taken for missing histology."""
        task = self.make_downloading_task()
        task.one.alyx.download_file.side_effect = HTTPError(
            "https://data.server/histology/...", 500, "Internal Server Error", {}, None
        )

        with self.assertRaises(HTTPError):
            task.ensure_local_reference_session_histology()
        self.assert_no_download_left_over()

    #
    # the unused routes of the histology: a data handler, then a hand-mounted Globus endpoint
    #

    def mock_globus(self, handler_class: mock.MagicMock, local_root: Path) -> mock.MagicMock:
        """Set up the Globus client of a mocked `ServerGlobusDataHandler`.

        Parameters
        ----------
        handler_class : unittest.mock.MagicMock
            The mocked handler class.
        local_root : pathlib.Path
            The root of the local endpoint.

        Returns
        -------
        unittest.mock.MagicMock
            The client, with a flatiron and a local endpoint, whose transfer writes the
            histology where the loader reads it.
        """
        globus = handler_class.return_value.globus
        globus.endpoints = {
            "local": {"id": "local-uuid", "root_path": str(local_root)},
            "flatiron_cortexlab": {"id": "endpoint-uuid"},
        }
        globus.mv.side_effect = self.write_histology_file
        return globus

    def test_unused_route_histology_transferred_over_globus(self):
        """Test that the histology is transferred into the reference session's collection."""
        task = self.make_downloading_task()
        with mock.patch("mpci.alignment.task.ServerGlobusDataHandler") as handler_class:
            globus = self.mock_globus(handler_class, self.root / "cortexlab" / "Subjects")
            self.assertEqual(self.histology_file, task._fetch_histology_via_globus())
            # a copy that is there is used as it is
            self.assertEqual(self.histology_file, task._fetch_histology_via_globus())

        globus.add_endpoint.assert_called_once_with(
            "endpoint-uuid", label="flatiron_histology", root_path="/histology/"
        )
        globus.mv.assert_called_once_with(
            "flatiron_histology",
            "local",
            ["cortexlab/SP000/2023-01-01/001/referenceImage.mlapdv.npy"],
            # relative to the local endpoint's root, the Subjects folder: the subject included
            ["SP000/2023-01-01/001/raw_imaging_data_00/reference/referenceImage.mlapdv.npy"],
        )
        task.one.alyx.download_file.assert_not_called()

    def test_unused_route_histology_downloaded_when_the_transfer_fails(self):
        """Test that the histology is downloaded over HTTP if the transfer brings nothing."""
        task = self.make_downloading_task()
        with mock.patch("mpci.alignment.task.ServerGlobusDataHandler") as handler_class:
            globus = self.mock_globus(handler_class, self.root / "cortexlab" / "Subjects")
            globus.mv.side_effect = None
            with self.assertLogs("mpci.alignment.task", "ERROR") as logs:
                self.assertEqual(self.histology_file, task._fetch_histology_via_globus())

        self.assertIn("left no", logs.output[0])
        url = task.one.alyx.download_file.call_args[0][0]
        self.assertEqual(
            "https://data.server/histology/cortexlab/SP000/2023-01-01/001/"
            "referenceImage.mlapdv.npy",
            url,
        )
        self.assert_no_download_left_over()

    def test_unused_route_histology_of_a_session_off_the_local_endpoint(self):
        """Test that a reference session outside the local endpoint's root is not transferred."""
        task = self.make_downloading_task()
        with mock.patch("mpci.alignment.task.ServerGlobusDataHandler") as handler_class:
            globus = self.mock_globus(handler_class, Path("/mnt/s0/Data/Subjects"))
            with self.assertLogs("mpci.alignment.task", "ERROR") as logs:
                self.assertEqual(self.histology_file, task._fetch_histology_via_globus())

        # the wording of the error depends on the Python version
        self.assertIn("failed, ValueError", logs.output[0])
        globus.mv.assert_not_called()
        task.one.alyx.download_file.assert_called_once()

    #
    # the reference session's reference stack
    #

    def test_reference_stack_is_read_where_it_lies(self):
        """Test that the stack and its metadata are read in the reference session itself."""
        task = self.make_task()
        self.assertEqual(
            self.reference_collection / "referenceImage.stack.tif",
            task.ensure_local_reference_session_reference_stack(),
        )
        self.assertEqual(
            self.reference_collection / "referenceImage.meta.json",
            task.ensure_local_reference_session_reference_stack_metadata(),
        )

    def test_missing_reference_files_are_reported_missing(self):
        """Test that a reference stack or metadata that isn't there raises FileNotFoundError.

        That is what `infer_possible_corrections` takes to mean the lateral correction is not
        possible, rather than an error of the task.
        """
        (self.reference_collection / "referenceImage.stack.tif").unlink()
        (self.reference_collection / "referenceImage.meta.json").unlink()
        task = self.make_task(location="server")
        for ensure_local in (
            task.ensure_local_reference_session_reference_stack,
            task.ensure_local_reference_session_reference_stack_metadata,
        ):
            with self.subTest(call=ensure_local.__name__):
                with self.assertRaises(FileNotFoundError):
                    ensure_local()
        # nothing was linked or written into the reference session
        self.assertEqual(
            ["referenceImage.points.json"],
            sorted(p.name for p in self.reference_collection.iterdir()),
        )

    def test_infer_possible_corrections_with_both_stacks(self):
        """Test that stacks of one shape allow the lateral correction, and so the histology."""
        self.write_histology_file()
        corrections = self.make_task().infer_possible_corrections()
        self.assertTrue(corrections["lateral_correct"])
        self.assertTrue(corrections["use_histology"])

    def test_infer_possible_corrections_without_histology(self):
        """Test that stacks of one shape without histology are not registered: no use for it."""
        task = self.make_task()
        # nothing is downloaded, so the reference session has no histology
        with mock.patch.object(task, "ensure_local_reference_session_histology"):
            corrections = task.infer_possible_corrections()
        self.assertFalse(corrections["use_histology"])
        self.assertFalse(corrections["lateral_correct"])

    def test_infer_possible_corrections_with_another_plane_count(self):
        """Test that stacks of different plane counts are registered, pairing planes by depth."""
        self.write_histology_file()
        write_reference_stack(self.ref_session_path, (N_STACK_PLANES + 2, *REF_STACK_SHAPE[1:]))
        set_stack_zs(self.ref_session_path, [25.0 * i for i in range(N_STACK_PLANES + 2)])
        corrections = self.make_task().infer_possible_corrections()
        self.assertTrue(corrections["lateral_correct"])
        self.assertTrue(corrections["use_histology"])

    def test_infer_possible_corrections_with_another_plane_shape(self):
        """Test that planes of different shapes rule out the lateral correction and histology."""
        self.write_histology_file()
        planes, height, width = REF_STACK_SHAPE
        write_reference_stack(self.ref_session_path, (planes, height + 2, width))
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            corrections = self.make_task().infer_possible_corrections()
        self.assertFalse(corrections["lateral_correct"])
        self.assertFalse(corrections["use_histology"])
        self.assertIn("differ in shape", logs.output[0])
        self.assertIn("histology is not used without the lateral correction", logs.output[1])

    def test_infer_possible_corrections_with_missing_planes(self):
        """Test that a stack of fewer planes than depths rules out the lateral correction."""
        self.write_histology_file()
        write_reference_stack(self.ref_session_path, (N_STACK_PLANES - 1, *REF_STACK_SHAPE[1:]))
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            corrections = self.make_task().infer_possible_corrections()
        self.assertFalse(corrections["lateral_correct"])
        self.assertFalse(corrections["use_histology"])
        self.assertTrue(corrections["tilt_correct"])
        self.assertIn(
            f"no lateral correction: the planes of the reference stack of {self.ref_session_path} "
            "have no known depth",
            logs.output[0],
        )
        self.assertIn("its tif has 3 planes for 4 depths", logs.output[0])

    def test_infer_possible_corrections_ignores_points_on_planes_of_no_known_depth(self):
        """Test that the points on a stack of fewer planes than depths give no tilt correction."""
        self.write_histology_file()
        write_reference_stack(self.session_path, (N_STACK_PLANES - 1, *REF_STACK_SHAPE[1:]))
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            corrections = self.make_task().infer_possible_corrections()
        self.assertFalse(corrections["tilt_correct"])
        self.assertFalse(corrections["lateral_correct"])
        self.assertIn("its brain surface points are not used", logs.output[0])

    def test_infer_possible_corrections_of_the_reference_session_with_missing_planes(self):
        """Test that the reference session, not registered onto itself, keeps its histology."""
        write_reference_stack(self.session_path, (N_STACK_PLANES - 1, *REF_STACK_SHAPE[1:]))
        histology_file = reference_meta_path(self.session_path).with_name(
            "referenceImage.mlapdv.npy"
        )
        np.save(histology_file, np.zeros((*REF_STACK_SHAPE[1:], 3), dtype="uint16"))
        with self.assertLogs("mpci.alignment.task", "WARNING"):
            corrections = self.make_task(
                reference_session_path=self.session_path
            ).infer_possible_corrections()
        self.assertTrue(corrections["lateral_correct"])
        self.assertTrue(corrections["use_histology"])
        self.assertFalse(corrections["tilt_correct"])

    def test_missing_reference_stack_rules_out_the_lateral_correction(self):
        """Test that a reference session without its stack still runs, without the correction."""
        (self.reference_collection / "referenceImage.stack.tif").unlink()
        task = self.make_task(location="server")
        with mock.patch.object(task, "ensure_local_reference_session_histology"):
            with self.assertLogs("mpci.alignment.task", "WARNING"):
                corrections = task.infer_possible_corrections()
        self.assertFalse(corrections["lateral_correct"])

    #
    # the subject's histology transform
    #

    def test_histology_transform_downloaded_over_http(self):
        """Test that both registration files are downloaded into the reference session."""
        task = self.make_downloading_task()
        local_folder = task.ensure_local_reference_session_histology_transform()

        # kept with the histology, in the reference collection
        self.assertEqual(self.transform_folder, local_folder)
        self.assertTrue(task.reference_data_loader.histology_transform.usable())
        remote_folder = (
            "https://data.server/histology/cortexlab/SP000/downsampledStacks_25/ARA2sample/"
        )
        self.assertEqual(
            [
                remote_folder + "brainregister-affine_downsampled-to-sample.txt",
                remote_folder + "brainregister-bspline_downsampled-to-sample.txt",
            ],
            [c[0][0] for c in task.one.alyx.download_file.call_args_list],
        )
        self.assert_no_download_left_over()

    def test_histology_transform_missing_on_the_server(self):
        """Test that a 404 raises FileNotFoundError and leaves no partial folder behind."""
        task = self.make_downloading_task()
        task.one.alyx.download_file.side_effect = HTTPError(
            "https://data.server/histology/...", 404, "Not Found", {}, None
        )

        with self.assertRaises(FileNotFoundError):
            task.ensure_local_reference_session_histology_transform()
        self.assertFalse(task.reference_data_loader.histology_transform.available())
        self.assert_no_download_left_over()

    #
    # without a reference session there is nothing to stage
    #

    def test_staging_needs_a_reference_session(self):
        """Test that both routes say so rather than failing obscurely."""
        task = self.make_task(reference_session_path=None)
        self.assertIsNone(task.reference_data_loader)
        for ensure_local in (
            task.ensure_local_reference_session_reference_stack,
            task.ensure_local_reference_session_histology,
        ):
            with self.subTest(call=ensure_local.__name__):
                with self.assertRaises(ValueError) as context:
                    ensure_local()
                self.assertIn("no reference session", str(context.exception))


class TestProcessing(AlignmentTestCase):
    """Tests for the interpolation, image registration and alignment pipeline methods."""

    def test_infer_possible_corrections_histology_3d(self):
        """Test that 3D histology is off, and that align_FOVs takes every correction."""
        task = self.make_task(reference_session_path=None)
        corrections = task.infer_possible_corrections()
        self.assertIs(False, corrections["histology_3d"])
        align_parameters = inspect.signature(task.align_FOVs).parameters
        self.assertLessEqual(corrections.keys(), align_parameters.keys())

    def test_task_imports_without_ibl_brain_transforms(self):
        """Test that the task module, and with it the 2D path, does not need the 3D dependency."""
        blocker = "import sys; sys.modules['ibl_brain_transforms'] = None; "
        result = subprocess.run(
            [sys.executable, "-c", blocker + "import mpci.alignment.task"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_histology_3d_needs_use_histology(self):
        """Test that the 3D path refuses to run without histology, before loading anything."""
        task = self.make_task()
        with self.assertRaisesRegex(ValueError, "use_histology"):
            task.align_FOVs(use_histology=False, histology_3d=True)

    def test_histology_3d_needs_tilt_correct(self):
        """Test that the 3D path refuses to run without the brain surface points."""
        task = self.make_task()
        with self.assertRaisesRegex(ValueError, "tilt_correct"):
            task.align_FOVs(use_histology=True, histology_3d=True, tilt_correct=False)

    def load_histology(self, ccf_idx: np.ndarray) -> np.ndarray:
        """Run `load_histology_mlapdv` on a given histology file, with an identity `ccf2xyz`.

        Parameters
        ----------
        ccf_idx : numpy.ndarray
            The (h, w, 3) uint16 content of `referenceImage.mlapdv.npy`.

        Returns
        -------
        numpy.ndarray
            The (h, w, 3) µm coordinates, which with the identity `ccf2xyz` are the flipped
            atlas indices times the voxel size.
        """
        task = self.make_task()
        # with ccf2xyz returning its input, the output shows the indices it was handed, in µm
        self.atlas.ccf2xyz.side_effect = lambda ccf, ccf_order: np.asarray(ccf, float) / 1e6
        histology = task.reference_data_loader.histology
        with (
            mock.patch.object(task, "ensure_local_reference_session_histology"),
            mock.patch.object(histology, "load", return_value=ccf_idx),
            mock.patch.object(histology, "validate"),
        ):
            mlapdv, _ = task.load_histology_mlapdv()
        return mlapdv

    def test_load_histology_flips_ap_onto_the_last_voxel(self):
        """Test that AP index i of n voxels lands on n - 1 - i, as in ibl-brain-transforms."""
        ccf_idx = np.array([[[10, 0, 5], [20, 527, 7]]], dtype="uint16")
        mlapdv = self.load_histology(ccf_idx)
        n_ap = self.atlas.label.shape[0]
        np.testing.assert_array_equal([n_ap - 1, 0], mlapdv[0, :, 1] / self.atlas.res_um)

    def test_load_histology_marks_pixels_without_histology_missing(self):
        """Test that all-zero pixels come out as NaN, and every other pixel stays finite."""
        ccf_idx = np.array([[[10, 0, 5], [0, 0, 0]], [[20, 30, 7], [0, 0, 1]]], dtype="uint16")
        mlapdv = self.load_histology(ccf_idx)
        missing = np.isnan(mlapdv)
        np.testing.assert_array_equal([[False, True], [False, False]], missing.all(axis=-1))
        self.assertFalse(missing.any(axis=-1)[~missing.all(axis=-1)].any())

    def test_interpolate_histology(self):
        """Test that the interpolator returns the ML/AP coordinates of the sampled pixels."""
        histo = histology_mlapdv()
        interpolator = MesoscopeFOVAlignment.interpolate_histology(histo, sigma=None)

        # on grid nodes the interpolation is exact, and DV is dropped
        last_row, last_column = np.array(REF_STACK_SHAPE[1:], dtype=float) - 1
        pixels = np.array([[0.0, 0.0], [3.0, 5.0], [last_row, last_column]])
        expected = np.array([histo[int(r), int(c), :2] for r, c in pixels])
        np.testing.assert_array_almost_equal(expected, interpolator(pixels))

        # positions outside the grid are extrapolated rather than filled with NaN
        self.assertFalse(np.isnan(interpolator(np.array([[-5.0, -5.0]]))).any())

    def test_interpolate_histology_smooths_around_missing_pixels(self):
        """Test that missing pixels do not pull their neighbours, and stay missing."""
        histo = np.full((8, 8, 3), 100.0)
        histo[3:5, 3:5] = np.nan
        interpolator = MesoscopeFOVAlignment.interpolate_histology(histo, sigma=1.5)

        rows, columns = np.meshgrid(np.arange(8.0), np.arange(8.0), indexing="ij")
        pixels = np.c_[rows.ravel(), columns.ravel()]
        values = interpolator(pixels)
        missing = np.isnan(histo[..., 0]).ravel()
        self.assertTrue(np.isnan(values[missing]).all())
        # linear interpolation in a cell with a missing corner is missing too, so only pixels
        # more than one pixel away from the hole are sure to have a value
        away = (np.abs(pixels - 3.5) > 2).any(axis=1)
        self.assertFalse(np.isnan(values[away]).any())
        # and no value is pulled towards zero by its missing neighbours
        np.testing.assert_array_almost_equal(100.0, values[~np.isnan(values)])

    def test_register_reference_stacks(self):
        """Test that the image transform is returned and written to disk."""
        task = self.make_task()
        transform = EuclideanTransform(np.eye(3))
        with (
            mock.patch(
                "mpci.alignment.task.register_stacks",
                return_value=(transform, REGISTRATION_DETAILS),
            ) as register_mock,
            mock.patch("mpci.alignment.task.apply_transform", side_effect=lambda stack, _: stack),
            mock.patch("mpci.alignment.task.evaluate", return_value=np.array([0.9])),
        ):
            result = task.register_reference_stacks(
                task.data_loader.reference_stack.path(),
                task.ensure_local_reference_session_reference_stack(),
                save_transform=True,
            )

        self.assertIs(transform, result)
        # both stacks are handed over with Y and X swapped
        stack, target_stack = register_mock.call_args[0]
        planes, height, width = REF_STACK_SHAPE
        self.assertEqual((planes, width, height), stack.shape)
        self.assertEqual(stack.shape, target_stack.shape)

        params = json.loads(
            (self.session_path / "alf" / "_gr_registration_keypoints.json").read_text()
        )
        self.assertEqual(0.9, params["quality_ncc"])
        self.assertTrue(params["applied"])
        self.assertEqual("orb_robust", params["method"])
        np.testing.assert_array_equal(np.eye(3), params["warp_matrix"])

    def test_register_reference_stacks_when_the_match_gets_worse(self):
        """Test that a transform that makes the match worse is not applied, with a warning."""
        task = self.make_task()
        transform = EuclideanTransform(translation=(3.0, 4.0))
        with (
            mock.patch(
                "mpci.alignment.task.register_stacks",
                return_value=(transform, REGISTRATION_DETAILS),
            ),
            mock.patch("mpci.alignment.task.apply_transform", side_effect=lambda stack, _: stack),
            mock.patch(
                "mpci.alignment.task.evaluate", side_effect=[np.array([0.8]), np.array([0.7])]
            ),
            self.assertLogs("mpci.alignment.task", "WARNING") as logs,
        ):
            result = task.register_reference_stacks(
                task.data_loader.reference_stack.path(),
                task.ensure_local_reference_session_reference_stack(),
                save_transform=True,
            )

        np.testing.assert_array_equal(np.eye(3), result.params)
        self.assertIn("makes the match worse", logs.output[0])
        # the rejected transform is still recorded
        params = json.loads(
            (self.session_path / "alf" / "_gr_registration_keypoints.json").read_text()
        )
        self.assertFalse(params["applied"])
        np.testing.assert_array_equal(transform.params, params["warp_matrix"])

    def test_register_reference_stacks_when_the_registration_fails(self):
        """Test that a failed registration gives the identity, with a warning."""
        task = self.make_task()
        with (
            mock.patch(
                "mpci.alignment.task.register_stacks",
                side_effect=StackRegistrationError("no keypoints were matched on any plane"),
            ),
            self.assertLogs("mpci.alignment.task", "WARNING") as logs,
        ):
            result = task.register_reference_stacks(
                task.data_loader.reference_stack.path(),
                task.ensure_local_reference_session_reference_stack(),
            )

        np.testing.assert_array_equal(np.eye(3), result.params)
        self.assertIn("registration failed", logs.output[0])

    def test_register_reference_stacks_with_another_plane_count(self):
        """Test that stacks of different plane counts, without depths, give the identity."""
        write_reference_stack(self.ref_session_path, (N_STACK_PLANES + 2, *REF_STACK_SHAPE[1:]))
        task = self.make_task()
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            result = task.register_reference_stacks(
                task.data_loader.reference_stack.path(),
                task.ensure_local_reference_session_reference_stack(),
            )
        np.testing.assert_array_equal(np.eye(3), result.params)
        self.assertIn(f"{N_STACK_PLANES} and {N_STACK_PLANES + 2} planes", logs.output[0])

    def test_register_reference_stacks_pairs_planes_by_depth(self):
        """Test that each plane is registered onto the reference stack at its depth."""
        task = self.make_task()
        with mock.patch(
            "mpci.alignment.task.register_stacks",
            return_value=(EuclideanTransform(), REGISTRATION_DETAILS),
        ) as register_mock:
            task.register_reference_stacks(
                task.data_loader.reference_stack.path(),
                task.ensure_local_reference_session_reference_stack(),
                # this session's stack starts one plane above the reference session's
                plane_depths=(
                    np.array([0.0, 25.0, 50.0, 75.0]),
                    np.array([25.0, 50.0, 75.0, 100.0]),
                ),
            )

        # both sessions have the same fixture stack, its first plane above the reference stack
        full_stack = np.swapaxes(tifffile.imread(task.data_loader.reference_stack.path()), 1, 2)
        stack, target_stack = register_mock.call_args[0]
        np.testing.assert_array_equal(full_stack[1:], stack)
        np.testing.assert_array_equal(full_stack[:3], target_stack)

    def test_get_plane_depths_below_surface(self):
        """Test that each stack's planes are measured from its own surface and cortical depth."""
        for path in (self.session_path, self.ref_session_path):
            set_stack_zs(path, [-50.0, -25.0, 0.0, 25.0])
        # the reference session's points were picked 40 µm below its surface
        reference_meta_path(self.ref_session_path).with_name(
            "referenceImage.points.json"
        ).write_text(
            json.dumps({"points": reference_stack_metadata()["points"], "cortical_depth": 40})
        )
        depths, ref_depths = self.make_task().get_plane_depths_below_surface()

        # the fixture points are on planes 2, 3 and 3
        surface_z = np.mean([0.0, 25.0, 25.0])
        np.testing.assert_allclose(depths, np.array([-50.0, -25.0, 0.0, 25.0]) - surface_z)
        np.testing.assert_allclose(
            ref_depths, np.array([-50.0, -25.0, 0.0, 25.0]) - surface_z + 40
        )

    def test_get_plane_depths_below_surface_without_points(self):
        """Test that the planes are paired by index without the reference session's points."""
        for path in (self.session_path, self.ref_session_path):
            set_stack_zs(path, [-50.0, -25.0, 0.0, 25.0])
        remove_surface_points(self.ref_session_path)
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            self.assertIsNone(self.make_task().get_plane_depths_below_surface())
        self.assertIn(f"no brain surface points for {self.ref_session_path}", logs.output[0])

    def test_get_plane_depths_below_surface_with_a_given_depth(self):
        """Test that the planes are paired by index when a depth replaces the points."""
        for path in (self.session_path, self.ref_session_path):
            set_stack_zs(path, [-50.0, -25.0, 0.0, 25.0])
        task = self.make_task(depth_below_surface_um=150.0)
        with self.assertLogs("mpci.alignment.task", "WARNING") as logs:
            self.assertIsNone(task.get_plane_depths_below_surface())
        self.assertIn("paired by index", logs.output[0])

    def test_get_plane_depths_below_surface_with_missing_planes(self):
        """Test that a stack of fewer planes than depths has planes of no known depth."""
        set_stack_zs(self.ref_session_path, [-50.0, -25.0, 0.0, 25.0, 50.0])
        with self.assertRaisesRegex(
            ValueError,
            re.escape(f"the reference stack of {self.ref_session_path} have no known depth")
            + ".*its tif has 4 planes for 5 depths",
        ):
            self.make_task().get_plane_depths_below_surface()

    def align_without_corrections(self, task: MesoscopeFOVAlignment, **corrections):
        """Run `align_FOVs` with every correction off, against a stand-in atlas.

        The surface projection keeps each point where it is, and the step into the brain records
        the depth it was given, so that a test can check which depths the FOVs got. With
        `use_histology`, the histology is the synthetic one of `histology_mlapdv`.

        Parameters
        ----------
        task : MesoscopeFOVAlignment
            The task to align.
        **corrections : dict
            Corrections to switch on after all, e.g. `lateral_correct=True`.

        Returns
        -------
        plane2brain.projections.Projection
            What `align_FOVs` returned.
        list
            The depth handed to the step into the brain, one entry per FOV.
        """
        atlas = mock.MagicMock()
        atlas.get_dv_for_mlap.side_effect = lambda mlap: np.c_[mlap, np.full(len(mlap), -200.0)]
        atlas.get_plane_at_point_mlap.return_value = mock.Mock(normal=np.array([0.0, 0.0, 1.0]))
        depths = []

        def step_down(on_surface, atlas, depth):
            depths.append(depth)
            return on_surface

        with (
            mock.patch("mpci.alignment.task.ProjectionAtlas", return_value=atlas) as atlas_class,
            mock.patch(
                "mpci.alignment.task.project_onto_surface",
                side_effect=lambda on_plane, atlas, normal: on_plane,
            ),
            mock.patch("mpci.alignment.task.project_down_from_surface", side_effect=step_down),
            mock.patch.object(
                task, "load_histology_mlapdv", return_value=(histology_mlapdv(), None)
            ),
        ):
            projection = task.align_FOVs(
                **{
                    "use_histology": False,
                    "lateral_correct": False,
                    "tilt_correct": False,
                    "debug": True,
                }
                | corrections
            )
        # kept for the tests of how the atlas is built
        self.atlas_class = atlas_class
        return projection, depths

    def assert_depths(self, projection, depths: list, expected: float) -> None:
        """Assert that every FOV was stepped into the brain by the expected depth.

        Parameters
        ----------
        projection : plane2brain.projections.Projection
            What `align_FOVs` returned.
        depths : list
            The depths `align_without_corrections` recorded.
        expected : float
            The depth every pixel should have, in µm.
        """
        # plane2brain keeps the depth as one value per pixel
        self.assertEqual(N_FOV, len(depths))
        for depth, image in zip(depths, projection.plane.images):
            np.testing.assert_array_equal(expected, depth)
            np.testing.assert_array_equal(expected, image.depth_below_surface)
        for in_brain in projection.coordinates["in_brain"].values():
            self.assertFalse(np.isnan(in_brain).any())

    def test_align_FOVs_without_surface_points(self):
        """Test that a session without brain surface points has no depth unless given one."""
        remove_surface_points(self.session_path)
        task = self.make_task()

        with self.assertRaisesRegex(ValueError, "depth_below_surface_um"):
            self.align_without_corrections(task)

    def test_align_FOVs_with_placeholder_surface_points(self):
        """Test that the empty placeholders the GUI saves when nothing was picked are no points."""
        remove_surface_points(self.session_path)
        reference_path = self.session_path / "raw_imaging_data_00" / "reference"
        (reference_path / "referenceImage.points.json").write_text(
            json.dumps({"range": [0, 3], "points": [{}, {}, {}]})
        )
        task = self.make_task()

        with self.assertRaisesRegex(ValueError, "no brain surface points"):
            self.align_without_corrections(task)

    def test_align_FOVs_with_a_given_depth(self):
        """Test that a depth given to the task places every FOV, with or without points.

        Runs in debug mode, which projects a coarse grid of the fixture's FOVs.
        """
        task = self.make_task(depth_below_surface_um=150.0)

        # the fixture has points, which the given depth replaces
        with self.assertLogs("mpci.alignment.task", "WARNING"):
            projection, depths = self.align_without_corrections(task)
        self.assert_depths(projection, depths, 150.0)

        remove_surface_points(self.session_path)
        projection, depths = self.align_without_corrections(task)
        self.assert_depths(projection, depths, 150.0)

    def test_align_FOVs_does_not_register_the_reference_session_onto_itself(self):
        """Test that the reference session is taken as it is, as its own reference frame."""
        task = self.make_task(reference_session_path=self.session_path)
        with mock.patch.object(task, "register_reference_stacks") as register_mock:
            corrected, _ = self.align_without_corrections(
                task, use_histology=True, lateral_correct=True
            )
        register_mock.assert_not_called()

        # the same coordinates as without the correction
        uncorrected, _ = self.align_without_corrections(task, use_histology=True)
        for index, in_brain in corrected.coordinates["in_brain"].items():
            np.testing.assert_array_equal(uncorrected.coordinates["in_brain"][index], in_brain)

    def test_align_FOVs_registers_any_other_session(self):
        """Test that a session other than the reference session is registered onto it by depth."""
        task = self.make_task()
        plane_depths = (np.zeros(N_STACK_PLANES), np.zeros(N_STACK_PLANES))
        with (
            mock.patch.object(
                task, "register_reference_stacks", return_value=EuclideanTransform()
            ) as register_mock,
            mock.patch.object(task, "get_plane_depths_below_surface", return_value=plane_depths),
        ):
            self.align_without_corrections(task, use_histology=True, lateral_correct=True)
        register_mock.assert_called_once()
        self.assertIs(plane_depths, register_mock.call_args.kwargs["plane_depths"])

    def test_align_FOVs_refuses_surface_points_on_a_stack_whose_planes_mix_depths(self):
        """Test that the points of a stack whose planes mix depths are given no depth."""
        set_saved_channels(self.session_path, [1, 2])
        with self.assertRaisesRegex(ValueError, "have no known depth: it saved 2 channels"):
            self.align_without_corrections(self.make_task())

    def test_align_FOVs_refuses_surface_points_on_a_stack_with_missing_planes(self):
        """Test that the points of a stack of fewer planes than depths are given no depth."""
        write_reference_stack(self.session_path, (N_STACK_PLANES - 1, *REF_STACK_SHAPE[1:]))
        with self.assertRaisesRegex(ValueError, "3 planes for 4 depths") as error:
            self.align_without_corrections(self.make_task())
        self.assertIn("give the task depth_below_surface_um", str(error.exception))

    def test_align_FOVs_refuses_to_register_a_stack_of_several_frames_per_slice(self):
        """Test that this session's stack isn't registered if its planes mix depths.

        A depth given to the task replaces the brain surface points, so that no plane's z is
        read before the registration.
        """
        set_stack_zs(self.session_path, [-50.0, -50.0, -25.0, -25.0])
        task = self.make_task(depth_below_surface_um=150.0)
        with (
            mock.patch.object(task, "register_reference_stacks") as register_mock,
            self.assertLogs("mpci.alignment.task", "WARNING"),
            self.assertRaisesRegex(
                ValueError,
                re.escape(
                    f"the planes of the reference stack of {self.session_path} have no known depth"
                )
                + ".*4 z positions hold 2 depths",
            ),
        ):
            self.align_without_corrections(task, use_histology=True, lateral_correct=True)
        register_mock.assert_not_called()

    def test_align_FOVs_refuses_to_register_onto_a_reference_stack_of_two_channels(self):
        """Test that no session is registered onto a reference stack whose planes mix depths."""
        set_saved_channels(self.ref_session_path, [1, 2])
        task = self.make_task(depth_below_surface_um=150.0)
        with (
            mock.patch.object(task, "register_reference_stacks") as register_mock,
            self.assertLogs("mpci.alignment.task", "WARNING"),
            self.assertRaisesRegex(
                ValueError,
                re.escape(
                    f"the planes of the reference stack of {self.ref_session_path} have no known "
                    "depth"
                ),
            ),
        ):
            self.align_without_corrections(task, use_histology=True, lateral_correct=True)
        register_mock.assert_not_called()

    def test_align_FOVs_refuses_to_register_onto_a_reference_stack_with_missing_planes(self):
        """Test that no session is registered onto a stack of fewer planes than depths."""
        write_reference_stack(self.ref_session_path, (N_STACK_PLANES - 1, *REF_STACK_SHAPE[1:]))
        task = self.make_task(depth_below_surface_um=150.0)
        with (
            mock.patch.object(task, "register_reference_stacks") as register_mock,
            self.assertLogs("mpci.alignment.task", "WARNING"),
            self.assertRaisesRegex(ValueError, "its tif has 3 planes for 4 depths"),
        ):
            self.align_without_corrections(task, use_histology=True, lateral_correct=True)
        register_mock.assert_not_called()

    def test_align_FOVs_lateral_correct_needs_use_histology(self):
        """Test that the lateral correction can't run without the histology, which it serves."""
        task = self.make_task()
        with self.assertRaisesRegex(ValueError, "lateral_correct needs use_histology"):
            task.align_FOVs(use_histology=False, lateral_correct=True, tilt_correct=False)

    def test_align_FOVs_pins_the_surface_mesh(self):
        """Test that the atlas surface mesh is set by the task, not by plane2brain's defaults."""
        self.align_without_corrections(self.make_task())
        self.atlas_class.assert_called_once_with(
            res_um=25, surface_grid_um=100, surface_smoothing_um=100, mesh_method="grid"
        )

    def test_align_FOVs_writes_nothing_to_alyx(self):
        """Test that align_FOVs only computes, even on a task that registers."""
        task = self.make_task(write_outputs=True, register_data=True)
        self.align_without_corrections(task)
        task.one.alyx.json_field_update.assert_not_called()
        task.one.alyx.rest.assert_not_called()

    def test_align_FOVs_with_a_given_depth_refuses_tilt_correct(self):
        """Test that the tilt correction can't run, as the given depth replaces the points."""
        task = self.make_task(depth_below_surface_um=150.0)
        with self.assertRaisesRegex(ValueError, "tilt_correct"):
            task.align_FOVs(use_histology=False, lateral_correct=False, tilt_correct=True)

    def test_align_FOVs_with_invalid_surface_points(self):
        """Test that brain surface points that are there but invalid raise, not fall back."""
        remove_surface_points(self.session_path)
        # points without the stack plane they were picked on
        points = [{"coords": [0.2, 0.2]}, {"coords": [0.5, 0.8]}, {"coords": [0.8, 0.3]}]
        reference_path = self.session_path / "raw_imaging_data_00" / "reference"
        (reference_path / "referenceImage.points.json").write_text(json.dumps({"points": points}))
        task = self.make_task()

        with self.assertRaisesRegex(ValueError, "stack_idx"):
            self.align_without_corrections(task)

    def test_infer_possible_corrections_surface_points(self):
        """Test that the tilt correction is possible with points, valid or not, and no given depth.

        Points that are there but invalid have to reach align_FOVs and raise there, rather than
        make the session look like one without points.
        """
        task = self.make_task(reference_session_path=None)
        self.assertTrue(task.infer_possible_corrections()["tilt_correct"])

        # a given depth replaces the points, and with them the tilt
        given = self.make_task(reference_session_path=None, depth_below_surface_um=150.0)
        self.assertFalse(given.infer_possible_corrections()["tilt_correct"])

        remove_surface_points(self.session_path)
        self.assertFalse(task.infer_possible_corrections()["tilt_correct"])

    def test_run_estimate(self):
        """Test the full task for an ESTIMATE run, i.e. without histology available."""
        task = self.make_task(write_outputs=True, register_data=True)

        self.atlas.get_labels.return_value = np.ones((N_PX_PER_FOV, N_PX_PER_FOV), dtype=int)
        corrections = {"use_histology": False, "lateral_correct": True, "tilt_correct": True}
        with (
            mock.patch.object(task, "infer_possible_corrections", return_value=corrections),
            mock.patch.object(task, "align_FOVs", return_value=fake_projection()) as align_mock,
        ):
            outputs = task._run()

        # without histology the coordinates are an estimate, whatever else was possible
        self.assertIs(Provenance.ESTIMATE, task.provenance)
        align_mock.assert_called_once_with(**corrections, debug=task.debug)
        # one metadata file plus an MLAPDV and a brain location dataset per FOV
        self.assertEqual(1 + 2 * N_FOV, len(outputs))
        for i in range(N_FOV):
            fov_path = self.session_path / "alf" / f"FOV_{i:02}"
            self.assertTrue((fov_path / "mpciMeanImage.mlapdv_estimate.npy").exists())
            expected = fov_path / "mpciMeanImage.brainLocationIds_ccf_2017_estimate.npy"
            self.assertTrue(expected.exists())

    def test_run_histology(self):
        """Test the full task for a HISTOLOGY run, i.e. with the histology resolved."""
        task = self.make_task(write_outputs=True, register_data=False)

        self.atlas.get_labels.return_value = np.ones((N_PX_PER_FOV, N_PX_PER_FOV), dtype=int)
        corrections = {"use_histology": True, "lateral_correct": True, "tilt_correct": True}
        with (
            mock.patch.object(task, "infer_possible_corrections", return_value=corrections),
            mock.patch.object(
                task, "load_histology_mlapdv", return_value=(histology_mlapdv(), None)
            ),
            mock.patch.object(task, "align_FOVs", return_value=fake_projection()) as align_mock,
        ):
            _ = task._run()

        self.assertIs(Provenance.HISTOLOGY, task.provenance)
        align_mock.assert_called_once_with(**corrections, debug=task.debug)

        for i in range(N_FOV):
            fov_path = self.session_path / "alf" / f"FOV_{i:02}"
            self.assertTrue((fov_path / "mpciMeanImage.mlapdv.npy").exists())
            expected = fov_path / "mpciMeanImage.brainLocationIds_ccf_2017.npy"
            self.assertTrue(expected.exists())

    def metadata_on_disk(self) -> dict:
        """Read back the raw imaging metadata of the session's first imaging bout.

        Returns
        -------
        dict
            Contents of the `_ibl_rawImagingData.meta.json` the task writes to.
        """
        path = self.session_path / "raw_imaging_data_00" / "_ibl_rawImagingData.meta.json"
        return json.loads(path.read_text())

    def run_for_metadata(self, use_histology: bool, **kwargs) -> MesoscopeFOVAlignment:
        """Run the task far enough to have it update and write the metadata.

        Only the alignment itself is stubbed out, so that what reaches the metadata is what
        `_run` really put there.

        Parameters
        ----------
        use_histology : bool
            Whether the run resolves the histology, which decides its provenance.
        **kwargs : dict
            Keyword arguments overriding the defaults passed to `MesoscopeFOVAlignment`.

        Returns
        -------
        MesoscopeFOVAlignment
            The task after its run. The paths its run returned are kept in `self.outputs`.
        """
        task = self.make_task(**{"write_outputs": True, "register_data": False} | kwargs)
        self.atlas.get_labels.return_value = np.ones((N_PX_PER_FOV, N_PX_PER_FOV), dtype=int)
        corrections = {
            "use_histology": use_histology,
            "lateral_correct": True,
            "tilt_correct": True,
        }
        with (
            mock.patch.object(task, "infer_possible_corrections", return_value=corrections),
            mock.patch.object(
                task, "load_histology_mlapdv", return_value=(histology_mlapdv(), None)
            ),
            mock.patch.object(task, "align_FOVs", return_value=fake_projection()),
        ):
            self.outputs = task._run()
        return task

    def test_run_writes_the_updated_metadata(self):
        """Test that the FOV locations the run adds to the metadata reach the file on disk.

        The metadata is modified in place and written back, so what makes this worth testing
        is not the mutation but that the file is written after it rather than before.
        """
        # the fixture is the untouched acquisition metadata, so anything found below is ours
        self.assertFalse(any("MLAPDV" in fov for fov in self.metadata_on_disk()["FOV"]))

        self.run_for_metadata(use_histology=False)

        written = self.metadata_on_disk()
        self.assertEqual(N_FOV, len(written["FOV"]))
        for fov in written["FOV"]:
            self.assertEqual(["estimate"], list(fov["MLAPDV"]))
            self.assertEqual(["estimate"], list(fov["brainLocationIds"]))
            # pixel i was given the coordinates (i, i, i), so each corner is its flat index
            last = N_PX_PER_FOV - 1
            center = round(N_PX_PER_FOV / 2) - 1
            self.assertEqual(
                {
                    "topLeft": [0.0] * 3,
                    "topRight": [float(last)] * 3,
                    "bottomLeft": [float(last * N_PX_PER_FOV)] * 3,
                    "bottomRight": [float(last * N_PX_PER_FOV + last)] * 3,
                    "center": [float(center * N_PX_PER_FOV + center)] * 3,
                },
                fov["MLAPDV"]["estimate"],
            )
            # the labels are all ones, so every corner reads back the same brain location
            self.assertEqual({1}, set(fov["brainLocationIds"]["estimate"].values()))

    def test_run_writes_the_metadata_of_every_imaging_bout(self):
        """Test that every imaging bout's metadata gets the FOV locations and the center."""
        bouts = [self.session_path / f"raw_imaging_data_0{i}" for i in range(2)]
        bouts[1].mkdir()
        shutil.copy(RAW_IMAGING_META_FILE, bouts[1] / "_ibl_rawImagingData.meta.json")

        self.run_for_metadata(use_histology=True)

        meta_files = [bout / "_ibl_rawImagingData.meta.json" for bout in bouts]
        written = [json.loads(path.read_text()) for path in meta_files]
        reference_meta = json.loads(reference_meta_path(self.session_path).read_text())
        for meta in written:
            self.assertEqual(reference_meta["centerMM"], meta["centerMM"])
            for fov in meta["FOV"]:
                self.assertEqual(["histology"], list(fov["MLAPDV"]))
        # the bouts share their FOVs, and so their locations
        self.assertEqual(
            [fov["MLAPDV"] for fov in written[0]["FOV"]],
            [fov["MLAPDV"] for fov in written[1]["FOV"]],
        )
        for path in [*meta_files, reference_meta_path(self.session_path)]:
            self.assertIn(path, self.outputs)

    def test_run_writes_the_metadata_of_either_provenance(self):
        """Test that a HISTOLOGY run writes its locations, and the craniotomy center with them.

        An ESTIMATE run used to be the one that never wrote, so both are covered here.
        """
        self.run_for_metadata(use_histology=True)

        written = self.metadata_on_disk()
        for fov in written["FOV"]:
            self.assertEqual(["histology"], list(fov["MLAPDV"]))
            self.assertEqual(["histology"], list(fov["brainLocationIds"]))
        # a HISTOLOGY run also resolves the craniotomy center into the same file
        self.assertIn("ML_resolved", written["centerMM"])

    def test_run_leaves_the_metadata_alone_without_write_outputs(self):
        """Test that nothing is written to the metadata file when `write_outputs` is off."""
        before = self.metadata_on_disk()

        self.run_for_metadata(use_histology=False, write_outputs=False)

        self.assertEqual(before, self.metadata_on_disk())

    def test_run_without_write_outputs_creates_no_folder(self):
        """Test that a dry run creates no FOV folder, and lists the files it would write."""
        task = self.make_task(write_outputs=False)
        self.atlas.get_labels.return_value = np.ones((N_PX_PER_FOV, N_PX_PER_FOV), dtype=int)
        corrections = {"use_histology": False, "lateral_correct": False, "tilt_correct": True}
        with (
            mock.patch.object(task, "infer_possible_corrections", return_value=corrections),
            mock.patch.object(task, "align_FOVs", return_value=fake_projection()),
        ):
            outputs = task._run()

        self.assertEqual([], list(self.session_path.joinpath("alf").iterdir()))
        # one metadata file plus an MLAPDV and a brain location dataset per FOV
        self.assertEqual(1 + 2 * N_FOV, len(outputs))
        self.assertFalse(any(path.exists() for path in outputs if "alf" in path.parts))

    def test_run_records_the_craniotomy_center_without_a_cache(self):
        """Test that a HISTOLOGY run records the center it finds in the histology.

        Neither session's metadata holds a center cached by an earlier run, which used to stop
        a HISTOLOGY run.
        """
        for session_path in (self.session_path, self.ref_session_path):
            drop_cached_center(session_path)
        place_craniotomy_circle(self.ref_session_path, (1000, 20))

        self.run_for_metadata(use_histology=True)

        expected_mm = histology_mlapdv()[1000, 20, :2] / 1e3
        recorded = json.loads(reference_meta_path(self.session_path).read_text())["centerMM"]
        np.testing.assert_array_equal(
            expected_mm, [recorded["ML_resolved"], recorded["AP_resolved"]]
        )
        # carried over into this session's raw imaging metadata
        carried = self.metadata_on_disk()["centerMM"]
        np.testing.assert_array_equal(
            expected_mm, [carried["ML_resolved"], carried["AP_resolved"]]
        )
        # the reference session's metadata is only read
        reference = json.loads(reference_meta_path(self.ref_session_path).read_text())
        self.assertNotIn("ML_resolved", reference["centerMM"])

    def test_run_leaves_the_reference_metadata_alone_without_write_outputs(self):
        """Test that a HISTOLOGY run without `write_outputs` doesn't record the center."""
        before = reference_meta_path(self.session_path).read_text()

        self.run_for_metadata(use_histology=True, write_outputs=False)

        self.assertEqual(before, reference_meta_path(self.session_path).read_text())

    def test_run_registers_the_craniotomy_center(self):
        """Test that only the reference session, and only with `register_data`, writes to Alyx."""
        cases = [
            # (reference session, register_data, whether the center is registered)
            (self.session_path, True, True),
            (self.ref_session_path, True, False),
            (self.session_path, False, False),
        ]
        for reference_session_path, register_data, registered in cases:
            with (
                self.subTest(
                    reference_session=reference_session_path.parent.name,
                    register_data=register_data,
                ),
                mock.patch.object(
                    MesoscopeFOVAlignment, "register_subject_craniotomy"
                ) as register_mock,
                mock.patch.object(MesoscopeFOVAlignment, "register_fovs"),
            ):
                self.run_for_metadata(
                    use_histology=True,
                    register_data=register_data,
                    reference_session_path=reference_session_path,
                )
                self.assertEqual(registered, register_mock.called)


class TestCraniotomyCenter(AlignmentTestCase):
    """Tests for looking up the craniotomy center in the histology, and for recording it."""

    # off the image center and off the diagonal, so that an image-center assumption or swapped
    # axes would land somewhere else
    PIXEL = (1000, 20)

    def test_get_craniotomy_center(self):
        """Test that the center is the histology at the reference session's circle."""
        place_craniotomy_circle(self.ref_session_path, self.PIXEL)
        # this session's circle marks another pixel, which is ignored
        place_craniotomy_circle(self.session_path, (3000, 60))
        task = self.make_task()
        histology = histology_mlapdv()

        center = task.get_craniotomy_center(histology)

        np.testing.assert_array_equal(histology[self.PIXEL][:2], center)

    def test_write_craniotomy_center(self):
        """Test that the center is written to the metadata in mm, keeping everything else."""
        task = self.make_task(write_outputs=True)
        ref_image_meta = task.data_loader.reference_stack_metadata.load()
        before = json.loads(reference_meta_path(self.session_path).read_text())

        path = task.write_craniotomy_center(ref_image_meta, np.array([2400.0, -1700.0]))

        written = json.loads(path.read_text())
        self.assertEqual(reference_meta_path(self.session_path), path)
        self.assertEqual(2.4, written["centerMM"]["ML_resolved"])
        self.assertEqual(-1.7, written["centerMM"]["AP_resolved"])
        expected = before
        expected["centerMM"] |= {"ML_resolved": 2.4, "AP_resolved": -1.7}
        self.assertEqual(expected, written)

    def register(self, subject_json: dict | None, target: list, meta_target=(2.6, -2.0)):
        """Run `register_subject_craniotomy` against a stand-in Alyx.

        Parameters
        ----------
        subject_json : dict or None
            The subject's JSON field as Alyx holds it.
        target : list
            The `craniotomy_00` center the craniotomy surgery records.
        meta_target : tuple of float
            The target the reference stack metadata records.

        Returns
        -------
        dict
            The `craniotomy_00` entry sent to Alyx.
        """
        task = self.make_task(write_outputs=True, register_data=True)
        ref_image_meta = task.data_loader.reference_stack_metadata.load()
        ref_image_meta["centerMM"]["ML"], ref_image_meta["centerMM"]["AP"] = meta_target

        def rest(endpoint, action, **kwargs):
            if endpoint == "subjects":
                return {"json": subject_json}
            return [{"json": {"craniotomy_00": {"center": target}}}]

        with (
            mock.patch.object(task.one.alyx, "rest", side_effect=rest),
            mock.patch.object(task.one.alyx, "json_field_update") as update_mock,
        ):
            task.register_subject_craniotomy(
                ref_image_meta, np.array([2438.14, -1726.94]), np.array([0.36, 0.12, 0.92])
            )
        update_mock.assert_called_once()
        args, kwargs = update_mock.call_args
        self.assertEqual(("subjects", "SP000"), args)
        (entry,) = kwargs["data"].values()
        self.assertEqual(["craniotomy_00"], list(kwargs["data"]))
        return entry

    def test_register_subject_craniotomy(self):
        """Test that the center, its normal and the target are merged into the subject's entry."""
        subject_json = {
            "craniotomy_00": {
                "center": [2.6, -2.0],
                "surface_normal_unit_vector": [0, 0, 1],
                "x": 1,
            }
        }
        with self.assertNoLogs("mpci.alignment.task", "WARNING"):
            entry = self.register(subject_json, target=[2.6, -2.0])

        self.assertEqual([2.6, -2.0], entry["center"])
        np.testing.assert_allclose([2.438, -1.727], entry["center_resolved"])
        self.assertEqual([0.36, 0.12, 0.92], entry["surface_normal_unit_vector"])
        # what only the subject's entry had is kept
        self.assertEqual(1, entry["x"])

    def test_register_subject_craniotomy_creates_the_entry(self):
        """Test that a subject never registered before gets its craniotomy entry created."""
        for subject_json in ({}, None):
            with self.subTest(subject_json=subject_json):
                entry = self.register(subject_json, target=[2.6, -2.0])
                self.assertEqual(
                    {"center", "center_resolved", "surface_normal_unit_vector"}, set(entry)
                )

    def test_register_subject_craniotomy_warns_about_a_different_target(self):
        """Test that a metadata target differing from the surgery's is reported, not used."""
        with self.assertLogs("mpci.alignment.task", "WARNING"):
            entry = self.register({}, target=[2.6, -2.0], meta_target=(2.7, -2.6))
        self.assertEqual([2.6, -2.0], entry["center"])

    def test_register_subject_craniotomy_at_the_origin(self):
        """Test that a target of (0, 0), a window on the midline at lambda, is like any other."""
        with self.assertNoLogs("mpci.alignment.task", "WARNING"):
            entry = self.register({}, target=[0.0, 0.0], meta_target=(0.0, 0.0))
        self.assertEqual([0.0, 0.0], entry["center"])

    def test_register_subject_craniotomy_refusals(self):
        """Test that several craniotomies, or a surgery without a target, are refused."""
        task = self.make_task(write_outputs=True, register_data=True)
        ref_image_meta = task.data_loader.reference_stack_metadata.load()
        cases = {
            "several craniotomies": (
                {"craniotomy_00": {}, "craniotomy_01": {}},
                [{"json": {"craniotomy_00": {"center": [2.6, -2.0]}}}],
                NotImplementedError,
            ),
            "no target in the surgery": ({}, [{"json": {}}], ValueError),
        }
        for case, (subject_json, surgeries, error) in cases.items():
            with self.subTest(case):

                def rest(endpoint, action, subject_json=subject_json, surgeries=surgeries, **_):
                    return {"json": subject_json} if endpoint == "subjects" else surgeries

                with (
                    mock.patch.object(task.one.alyx, "rest", side_effect=rest),
                    mock.patch.object(task.one.alyx, "json_field_update") as update_mock,
                    self.assertRaises(error),
                ):
                    task.register_subject_craniotomy(
                        ref_image_meta, np.array([2438.0, -1727.0]), np.array([0.0, 0.0, 1.0])
                    )
                update_mock.assert_not_called()


class TestReferenceImageTools(unittest.TestCase):
    """Tests for building the reference image from the reference stack's ScanImage metadata."""

    def test_create_reference_image_single_roi_as_dict(self):
        """Test that a single Roi stored as a dict gives the same image as a one-element list."""
        meta = reference_stack_metadata()["rawScanImageMeta"]
        rois = meta["Artist"]["RoiGroups"]["imagingRoiGroup"]
        size_px = np.array([100, 50])
        pixels = np.array([[0.0, 0.0], [99.0, 49.0], [12.5, 30.0]])

        rois["rois"] = [rois["rois"][0]]
        as_list = reference_image_tools.create_reference_image(meta, size_px, dims=("Y", "X"))
        rois["rois"] = rois["rois"][0]
        as_dict = reference_image_tools.create_reference_image(meta, size_px, dims=("Y", "X"))

        np.testing.assert_array_equal(
            as_list.coordinate_systems.transform(pixels, "pixel", "um_global"),
            as_dict.coordinate_systems.transform(pixels, "pixel", "um_global"),
        )


class TestAlyx(AlignmentTestCase):
    """Tests for the methods writing to Alyx."""

    def test_delete_registered_fovs(self):
        """Test that every FOV listed for this session and provenance is deleted."""
        task = self.make_task()
        task.provenance = Provenance.ESTIMATE
        fovs = [{"id": "fov-0"}, {"id": "fov-1"}]

        with mock.patch.object(task.one.alyx, "rest", side_effect=[fovs, None, None]) as rest_mock:
            task.delete_registered_fovs()

        self.assertEqual(3, rest_mock.call_count)  # one list, two deletes
        self.assertEqual(("fields-of-view", "delete", "fov-0"), rest_mock.call_args_list[1][0])
        self.assertEqual(("fields-of-view", "delete", "fov-1"), rest_mock.call_args_list[2][0])

    def registrable_meta(self, task: MesoscopeFOVAlignment) -> dict:
        """Give every FOV of the fixture an ESTIMATE location and brain regions of its own.

        FOV i lies in the brain regions [0, i + 1], read back from its mean image file, so that
        each location can be traced to its FOV.

        Parameters
        ----------
        task : MesoscopeFOVAlignment
            The task whose raw imaging metadata is loaded.

        Returns
        -------
        dict
            The raw imaging metadata, with the FOVs' locations.
        """
        meta = task.data_loader.raw_imaging_metadata.load()
        for i, fov in enumerate(meta["FOV"]):
            fov["MLAPDV"] = {"estimate": MLAPDV_CORNERS}
            fov_path = self.session_path / "alf" / f"FOV_{i:02}"
            fov_path.mkdir()
            filename = "mpciMeanImage.brainLocationIds_ccf_2017_estimate.npy"
            np.save(fov_path / filename, np.array([0, i + 1, i + 1], dtype=int))
        return meta

    def test_register_fovs(self):
        """Test the FOV registration in dry mode: every FOV's payload, without hitting Alyx."""
        task = self.make_task()
        meta = self.registrable_meta(task)

        with mock.patch.object(task.one.alyx, "rest") as rest_mock:
            alyx_fovs = task.register_fovs(meta, Provenance.ESTIMATE)
            rest_mock.assert_not_called()

        self.assertEqual([f"FOV_{i:02}" for i in range(N_FOV)], [f["name"] for f in alyx_fovs])
        for i, fov in enumerate(alyx_fovs):
            (location,) = fov["location"]
            self.assertEqual([0, i + 1], location["brain_region"])
            self.assertEqual("E", location["provenance"])
            self.assertEqual([N_PX_PER_FOV, N_PX_PER_FOV, 1], location["n_xyz"])
            self.assertEqual([2317.2, 2862.7, 2317.3, 2862.7], location["x"])

    def test_register_fovs_refuses_corners_without_a_location(self):
        """Test that a NaN corner stops the registration before anything is sent to Alyx."""
        task = self.make_task(write_outputs=True, register_data=True)
        meta = task.data_loader.raw_imaging_metadata.load()
        for fov in meta["FOV"]:
            fov["MLAPDV"] = {"histology": dict(MLAPDV_CORNERS)}
        # one FOV with two corners where the histology has no value
        meta["FOV"][1]["MLAPDV"]["histology"]["topLeft"] = [float("nan")] * 3
        meta["FOV"][1]["MLAPDV"]["histology"]["bottomRight"] = [2862.7, float("nan"), -679.4]

        with mock.patch.object(task.one.alyx, "rest") as rest_mock:
            with self.assertRaisesRegex(ValueError, "FOV_01: topLeft, bottomRight") as context:
                task.register_fovs(meta, Provenance.HISTOLOGY)
            rest_mock.assert_not_called()
        self.assertIn("Nothing was sent to Alyx", str(context.exception))

    def test_register_fovs_live(self):
        """Test the Alyx calls the FOV registration makes when `register_data` is on."""
        task = self.make_task(write_outputs=True, register_data=True)
        meta = self.registrable_meta(task)
        # FOVs 0 and 1 are two slices of one ScanImage ROI, which makes them an imaging stack
        roi = meta["FOV"][0]["roiUUID"]
        meta["FOV"][1]["roiUUID"] = roi

        def rest(endpoint, action, **kwargs):
            """Stand in for Alyx: nothing registered yet, and an id for everything created."""
            if action == "list":
                return []
            data = kwargs["data"]
            if endpoint == "imaging-stack":
                return {"id": f"stack {data['name']}"}
            if endpoint == "fields-of-view":
                return {"id": f"fov {data['name']}", "location": []}
            return {"id": f"location of {data['field_of_view']}"}

        with mock.patch.object(task.one.alyx, "rest", side_effect=rest) as rest_mock:
            alyx_fovs = task.register_fovs(meta, Provenance.ESTIMATE)

        calls = [(c.args, c.kwargs.get("data")) for c in rest_mock.call_args_list]
        created = {
            endpoint: [data for args, data in calls if args == (endpoint, "create")]
            for endpoint in ("imaging-stack", "fields-of-view", "fov-location")
        }
        self.assertEqual([{"name": roi}], created["imaging-stack"])
        # the session's FOVs are listed before any is created, to decide between patch and create
        listing = calls.index((("fields-of-view", "list"), None))
        self.assertLess(listing, [args for args, _ in calls].index(("fields-of-view", "create")))
        expected = [
            {
                "session": task.eid,
                "imaging_type": "mesoscope",
                "name": f"FOV_{i:02}",
                "stack": f"stack {roi}" if i < 2 else None,
            }
            for i in range(N_FOV)
        ]
        self.assertEqual(expected, created["fields-of-view"])

        # one location per FOV, attached to it, with its own brain regions
        locations = created["fov-location"]
        self.assertEqual(
            [f"fov FOV_{i:02}" for i in range(N_FOV)], [d["field_of_view"] for d in locations]
        )
        self.assertEqual(
            [[0, i + 1] for i in range(N_FOV)], [d["brain_region"] for d in locations]
        )
        expected_keys = [
            "field_of_view",
            "default_provenance",
            "coordinate_system",
            "n_xyz",
            "provenance",
            "x",
            "y",
            "z",
            "brain_region",
        ]
        location = locations[0]
        self.assertCountEqual(expected_keys, location.keys())
        self.assertEqual("IBL-Allen", location["coordinate_system"])
        self.assertEqual("E", location["provenance"])
        self.assertEqual([N_PX_PER_FOV, N_PX_PER_FOV, 1], location["n_xyz"])
        self.assertEqual([2317.2, 2862.7, 2317.3, 2862.7], location["x"])
        self.assertEqual([-1599.8, -1625.2, -2181.4, -2206.9], location["y"])
        self.assertEqual([-535.5, -748.7, -466.3, -679.4], location["z"])

        # what comes back is Alyx's entries, each with its own location
        self.assertEqual(
            [[{"id": f"location of fov FOV_{i:02}"}] for i in range(N_FOV)],
            [fov["location"] for fov in alyx_fovs],
        )


#
# integration tests
#

# a session to align, and the histology-aligned reference session of the same subject, whose
# reference collection holds `referenceImage.mlapdv.npy`
INTEGRATION_SESSION = ("mesoscope", "SP058", "2024-07-24", "001")
INTEGRATION_REFERENCE_SESSION = ("mesoscope", "SP058", "2024-08-14", "001")


class TestIntegration(IntegrationTestCase):
    """End-to-end tests against real integration data.

    Unlike the rest of this module, these exercise the real atlases, the real image
    registration between two reference stacks and files pulled from the S3 integration data
    mount, so they auto-skip when `INTEGRATION_DATA_DIR` is not configured.
    """

    required_files = ["/".join(INTEGRATION_SESSION), "/".join(INTEGRATION_REFERENCE_SESSION)]
    # every test writes into the session, so each gets its own mirror
    _writable_scope = "test"

    def setUp(self) -> None:
        super().setUp()
        self.one = ONE(**TEST_DB)
        self.session_path = ALFPath(self.data_path.joinpath(*INTEGRATION_SESSION))
        self.ref_session_path = ALFPath(self.data_path.joinpath(*INTEGRATION_REFERENCE_SESSION))

        # the task writes the mean image datasets into alf, and patches both metadata files
        if self.session_path.joinpath("alf").exists():
            self.backup_alf(self.session_path)
        self.protect(self.session_path.glob("raw_imaging_data_*/_ibl_rawImagingData.meta.json"))
        self.protect(
            self.session_path.glob("raw_imaging_data_*/reference/referenceImage.meta.json")
        )

    def protect(self, paths) -> None:
        """Copy the given files to a temp dir and restore them on teardown.

        Backing up in place (e.g. alongside the original with a suffix) would leave a second
        file that wildcard-based lookups like `find_file` could pick up alongside the original,
        so the copies live outside the session tree entirely.

        Parameters
        ----------
        paths : iterable of pathlib.Path
            Files to copy aside and put back after the test.
        """
        backup_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, backup_dir, ignore_errors=True)
        for index, path in enumerate(paths):
            backup = backup_dir / f"{index}_{path.name}"
            shutil.copy(path, backup)
            self.addCleanup(shutil.move, backup, path)

    def make_task(self, **kwargs) -> MesoscopeFOVAlignment:
        """Build the task on the real session, writing outputs but leaving Alyx alone.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments overriding the defaults passed to `MesoscopeFOVAlignment`.

        Returns
        -------
        MesoscopeFOVAlignment
            A task with its `input_files`/`output_files` resolved.
        """
        kwargs = {
            "reference_session_path": self.ref_session_path,
            "one": self.one,
            "write_outputs": True,
            "register_data": False,
            "debug": False,
        } | kwargs
        task = MesoscopeFOVAlignment(self.session_path, **kwargs)
        task.get_signatures()
        return task

    def test_run_histology(self):
        """Test the full task against histology, exercising the real atlases end to end.

        Also covers the lateral shift correction against the reference session's stack and the
        tilt correction from the brain surface points, both unique to a real run.
        """
        # a synthetic histology stands in for the subject's, which the integration session may
        # not have; forcing it usable is what makes the run take the histology branch
        with (
            mock.patch.object(
                MesoscopeFOVAlignment,
                "load_histology_mlapdv",
                return_value=(histology_mlapdv(), None),
            ),
            mock.patch.object(HistologyLoader, "usable", return_value=True),
        ):
            task = self.make_task(debug=True)
            status = task.run()
        self.assertEqual(0, status, task.log)
        self.assertIs(Provenance.HISTOLOGY, task.provenance)

    def test_run_estimate(self):
        """Test the full task with the histology withheld.

        Without histology the task projects along the brain normal from the craniotomy center
        instead of looking coordinates up, which is what runs for any subject that has not
        been aligned to histology yet.
        """
        task = self.make_task(debug=True)
        # with the histology reported unusable the inference rules the lookup out
        with mock.patch.object(task.reference_data_loader.histology, "usable", return_value=False):
            status = task.run()
        self.assertEqual(0, status, task.log)
        self.assertIs(Provenance.ESTIMATE, task.provenance)


if __name__ == "__main__":
    unittest.main()
