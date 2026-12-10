"""Tests for mpci.

The integration tests write into their data folder, `INTEGRATION_DATA_DIR`: directly, or, with
`INTEGRATION_DATA_WRITABLE=0`, through the symlinks of ibllib's writable mirror whenever they
overwrite a file that is already there. So they must never run against the server's data under
`/mnt`, and importing this package refuses to if they would.
"""

import os
from pathlib import Path

from ibllib.tests.base import TEST_DB, IntegrationTest as IntegrationTestCase

_integration_data_dir = os.environ.get("INTEGRATION_DATA_DIR")
if _integration_data_dir and Path(_integration_data_dir).resolve().is_relative_to("/mnt"):
    raise RuntimeError(
        f"INTEGRATION_DATA_DIR={_integration_data_dir} is under /mnt. The integration tests write "
        "into their data folder, so they must not run against the server's data: point "
        "INTEGRATION_DATA_DIR at a copy outside /mnt."
    )

__all__ = ["TEST_DB", "IntegrationTestCase"]
