"""Tests for restart-safe cloud-identification completion markers."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


RUNNER_PATH = Path(__file__).parents[1] / "run_mcs_tbpf_mcsmip.py"
SPEC = importlib.util.spec_from_file_location("mcs_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class IdfeatureResumeTests(unittest.TestCase):
    timestamp = "19800201_000000"

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.tracking = Path(self.temporary.name) / "tracking"
        self.tracking.mkdir()
        self.config = {
            "tracking_outpath": f"{self.tracking}/",
            "cloudid_filebase": "cloudid_",
            "startdate": "19800201.0000",
            "enddate": "19800201.2300",
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_valid_cloudid(self, path: Path) -> None:
        basetime = (
            pd.to_datetime(self.timestamp, format="%Y%m%d_%H%M%S")
            - pd.Timestamp("1970-01-01")
        ).total_seconds()
        xr.Dataset(
            {
                "base_time": ("time", np.array([basetime])),
                "feature_number": (("time", "cell"), np.array([[1]], dtype=np.int64)),
                "nfeatures": ("time", np.array([1], dtype=np.int64)),
            }
        ).to_netcdf(path)

    def test_valid_existing_cloudid_is_backfilled_and_skipped(self) -> None:
        output = RUNNER.cloudid_output_path(self.config, self.timestamp)
        self.write_valid_cloudid(output)

        def must_not_run(*_args: object) -> None:
            raise AssertionError("existing valid cloud-ID output must be reused")

        result = RUNNER.run_idfeature_timestep(
            xr.Dataset(), self.config, self.timestamp, must_not_run
        )

        self.assertEqual(result, "skipped-existing")
        self.assertTrue(RUNNER.idfeature_completion_marker(self.config, self.timestamp).is_file())

    def test_no_cloud_result_is_checkpointed_and_skipped_on_retry(self) -> None:
        calls = 0

        def no_cloud(*_args: object) -> None:
            nonlocal calls
            calls += 1

        first = RUNNER.run_idfeature_timestep(
            xr.Dataset(), self.config, self.timestamp, no_cloud
        )

        def must_not_run(*_args: object) -> None:
            raise AssertionError("completion marker must skip retry")

        second = RUNNER.run_idfeature_timestep(
            xr.Dataset(), self.config, self.timestamp, must_not_run
        )

        self.assertEqual(first, "processed")
        self.assertEqual(second, "skipped-marker")
        self.assertEqual(calls, 1)
        self.assertFalse(RUNNER.cloudid_output_path(self.config, self.timestamp).exists())

    def test_invalid_cloudid_is_removed_and_reprocessed(self) -> None:
        output = RUNNER.cloudid_output_path(self.config, self.timestamp)
        output.write_text("not a NetCDF file", encoding="utf-8")
        calls = 0

        def replace_invalid(*_args: object) -> None:
            nonlocal calls
            calls += 1
            self.write_valid_cloudid(output)

        result = RUNNER.run_idfeature_timestep(
            xr.Dataset(), self.config, self.timestamp, replace_invalid
        )

        self.assertEqual(result, "processed")
        self.assertEqual(calls, 1)
        self.assertTrue(RUNNER.cloudid_file_is_valid(output, self.timestamp))
        self.assertTrue(RUNNER.idfeature_completion_marker(self.config, self.timestamp).is_file())


if __name__ == "__main__":
    unittest.main()
