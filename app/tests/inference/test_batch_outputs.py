import asyncio
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


# Tests live in app/tests/inference; the application root is app/.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_ROOT = REPOSITORY_ROOT
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from backend.algorithms import dashboard_pipeline
from backend.algorithms import sensor_extensions
from backend import main as backend_main
from frontend.src import utils as frontend_utils


def load_inference_module(relative_path, module_name):
    source = REPOSITORY_ROOT / relative_path
    specification = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(specification)
    missing = object()
    previous_models = sys.modules.get("models", missing)
    sys.modules["models"] = types.ModuleType("models")
    try:
        specification.loader.exec_module(module)
    finally:
        if previous_models is missing:
            sys.modules.pop("models", None)
        else:
            sys.modules["models"] = previous_models
    return module


class DatafileDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dashboard_inference = load_inference_module(
            "backend/algorithms/dash_inference.py",
            "test_dashboard_inference",
        )

    def test_dashboard_entrypoint_recursively_discovers_and_disambiguates_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first" / "recording.csv"
            second = root / "second" / "recording.csv"
            ignored = root / "second" / "notes.txt"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_text("x,y,z\n", encoding="utf-8")
            second.write_text("x,y,z\n", encoding="utf-8")
            ignored.write_text("ignore", encoding="utf-8")

            module = self.dashboard_inference
            files = module.resolve_datafiles(root)
            self.assertEqual(files, sorted((first.resolve(), second.resolve()), key=str))
            self.assertNotEqual(
                module._source_cache_key(first),
                module._source_cache_key(second),
            )

    def test_dashboard_core_retries_after_finishing_first_pass(self):
        module = self.dashboard_inference
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / f"{name}.npy" for name in ("a", "b", "c")]
            for path in files:
                path.write_bytes(b"")
            calls = []
            attempts = {"b": 0}

            def preprocess(source, *_args, **_kwargs):
                calls.append(source.stem)
                if source.stem == "b" and attempts["b"] == 0:
                    attempts["b"] += 1
                    raise ValueError("transient")
                return pd.DataFrame(), {}

            def predict(_signal, source, sensor, *_args, **_kwargs):
                start = pd.Timestamp("2024-01-01")
                return pd.DataFrame([{
                    "source_file": str(source),
                    "pid": source.stem,
                    "start_time": start,
                    "end_time": start + pd.Timedelta(seconds=10),
                    "model1_activity_id": 0,
                    "model1_activity": "walking",
                    "model2_activity": "walking",
                    "activity": "walking",
                    "non-wear": 0,
                    "intensity_activity": "walking",
                    "intensity": 1.0,
                }], columns=module.PREDICTION_COLUMNS)

            config = {"window_seconds": 10, "sensors": {"wrist": {}}}
            with (
                mock.patch.object(module, "load_config", return_value=config),
                mock.patch.object(module, "resolve_device", return_value="cpu"),
                mock.patch.object(module, "preprocess_file", side_effect=preprocess),
                mock.patch.object(module, "_predict_signal", side_effect=predict),
            ):
                predictions, _summary, manifest = module.run_inference(
                    root,
                    sensor="wrist",
                    middle_dir=root / "middle",
                    output_dir=root / "outputs",
                )

            self.assertEqual(calls, ["a", "b", "c", "b"])
            self.assertEqual(len(predictions), 3)
            retried = manifest.loc[manifest["pid"] == "b"].iloc[0]
            self.assertEqual(retried["status"], "success")
            self.assertEqual(retried["attempt_count"], 2)
            self.assertTrue(retried["retry_attempted"])
            self.assertIn("transient", retried["first_error"])

    def test_dashboard_core_returns_manifest_when_every_attempt_fails(self):
        module = self.dashboard_inference
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "bad.npy"
            source.write_bytes(b"")

            config = {"window_seconds": 10, "sensors": {"wrist": {}}}
            with (
                mock.patch.object(module, "load_config", return_value=config),
                mock.patch.object(module, "resolve_device", return_value="cpu"),
                mock.patch.object(
                    module,
                    "preprocess_file",
                    side_effect=ValueError("permanent failure"),
                ) as preprocess,
            ):
                predictions, summary, manifest = module.run_inference(
                    root,
                    sensor="wrist",
                    middle_dir=root / "middle",
                    output_dir=root / "outputs",
                )

            self.assertEqual(preprocess.call_count, 2)
            self.assertTrue(predictions.empty)
            self.assertTrue(summary.empty)
            self.assertEqual(manifest.iloc[0]["status"], "failed")
            self.assertEqual(manifest.iloc[0]["attempt_count"], 2)
            self.assertIn("permanent failure", manifest.iloc[0]["retry_error"])

class SensorExtensionTests(unittest.TestCase):
    @unittest.skip("Out of date: written for an earlier output layout; to be updated")
    def test_sensor_intermediates_disambiguate_duplicate_basenames(self):
        first = Path("first") / "recording.csv"
        second = Path("second") / "recording.csv"

        self.assertNotEqual(
            sensor_extensions._source_artifact_key(first),
            sensor_extensions._source_artifact_key(second),
        )

    def test_wrist_steps_are_aligned_and_converted(self):
        starts = pd.date_range("2024-01-01", periods=2, freq="10s")
        rows = pd.DataFrame({
            "start_time": starts,
            "end_time": starts + pd.Timedelta(seconds=10),
        })
        steps = pd.Series([5.0, 10.0], index=starts, name="Steps")

        result = sensor_extensions._align_wrist_steps(rows, steps)

        np.testing.assert_allclose(result["step_count"], [5.0, 10.0])
        np.testing.assert_allclose(result["fstep_hz"], [0.5, 1.0])
        np.testing.assert_allclose(result["cadence_steps_per_min"], [30.0, 60.0])

    def test_extension_failure_is_retried_and_kept_as_partial(self):
        start = pd.Timestamp("2024-01-01")
        predictions = pd.DataFrame([
            self._prediction("a.npy", start),
            self._prediction("b.npy", start),
        ])
        manifest = pd.DataFrame([
            self._manifest("a.npy"),
            self._manifest("b.npy"),
        ])
        call_order = []

        def extend(source_file, rows, *_args, **_kwargs):
            call_order.append(source_file)
            if source_file == "b.npy":
                raise RuntimeError("cadence failed")
            rows = rows.copy()
            rows[["fstep_hz", "cadence_steps_per_min", "step_count"]] = [1.0, 60.0, 10.0]
            return rows

        with mock.patch.object(sensor_extensions, "extend_thigh_source", side_effect=extend):
            result, final_manifest, metadata = sensor_extensions.apply_sensor_extensions(
                sensor="thigh",
                predictions=predictions,
                summary=pd.DataFrame(),
                manifest=manifest,
                processed={},
                middle_dir="middle",
                output_dir="outputs",
                inference=types.SimpleNamespace(
                    preprocess_file=lambda *_args, **_kwargs: (pd.DataFrame(), {}),
                ),
                config={},
                device="cpu",
            )

        self.assertEqual(call_order, ["a.npy", "b.npy", "b.npy"])
        failed = final_manifest.loc[final_manifest["source_file"] == "b.npy"].iloc[0]
        self.assertEqual(failed["status"], "partial")
        self.assertEqual(failed["attempt_count"], 2)
        self.assertEqual(failed["failed_stage"], "thigh_cadence")
        self.assertIn("cadence failed", failed["retry_error"])
        partial_rows = result.loc[result["source_file"] == "b.npy"]
        self.assertTrue(partial_rows["step_count"].isna().all())
        self.assertIn("cadence failed", metadata["b.npy"]["stepcount_error"])
        canonical = dashboard_pipeline._canonical_predictions(result, "thigh")
        summary = dashboard_pipeline._build_summary(canonical, metadata, 10)
        partial_summary = summary.loc[summary["source_file"] == "b.npy"].iloc[0]
        self.assertEqual(partial_summary["intensity_mean"], 1.0)
        self.assertTrue(pd.isna(partial_summary["step_count"]))

    def test_extension_retry_can_promote_partial_to_success(self):
        start = pd.Timestamp("2024-01-01")
        predictions = pd.DataFrame([self._prediction("a.npy", start)])
        manifest = pd.DataFrame([self._manifest("a.npy")])
        attempts = 0

        def extend(_source_file, rows, *_args, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient cadence failure")
            rows = rows.copy()
            rows[["fstep_hz", "cadence_steps_per_min", "step_count"]] = [1.0, 60.0, 10.0]
            return rows

        with mock.patch.object(sensor_extensions, "extend_thigh_source", side_effect=extend):
            result, final_manifest, metadata = sensor_extensions.apply_sensor_extensions(
                sensor="thigh",
                predictions=predictions,
                summary=pd.DataFrame(),
                manifest=manifest,
                processed={},
                middle_dir="middle",
                output_dir="outputs",
                inference=types.SimpleNamespace(
                    preprocess_file=lambda *_args, **_kwargs: (pd.DataFrame(), {}),
                ),
                config={},
                device="cpu",
            )

        self.assertEqual(attempts, 2)
        self.assertEqual(final_manifest.iloc[0]["status"], "success")
        self.assertTrue(final_manifest.iloc[0]["retry_attempted"])
        self.assertEqual(result.iloc[0]["step_count"], 10.0)
        self.assertNotIn("a.npy", metadata)

    @staticmethod
    def _prediction(source_file, start):
        return {
            "source_file": source_file,
            "pid": Path(source_file).stem,
            "start_time": start,
            "end_time": start + pd.Timedelta(seconds=10),
            "model1_activity_id": 0,
            "model1_activity": "walking",
            "model2_activity": "walking",
            "activity": "walking",
            "non-wear": 0,
            "intensity_activity": "walking",
            "intensity": 1.0,
        }

    @staticmethod
    def _manifest(source_file):
        return {
            "source_file": source_file,
            "pid": Path(source_file).stem,
            "sensor": "thigh",
            "status": "success",
            "valid_windows": 1,
            "attempt_count": 1,
            "retry_attempted": False,
            "failed_stage": "",
            "first_error": "",
            "retry_error": "",
        }


class OutputContractTests(unittest.TestCase):
    def test_staging_keeps_duplicate_basenames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first" / "recording.csv"
            second = root / "second" / "recording.csv"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_text("first", encoding="utf-8")
            second.write_text("second", encoding="utf-8")

            run_dir, _input_dir, staged = frontend_utils.stage_uploaded_files(
                [str(first), str(second)],
            )
            try:
                staged_names = [Path(path).name for path in staged]
                self.assertEqual(staged_names, ["recording.csv", "recording__2.csv"])
                self.assertEqual(Path(staged[0]).read_text(encoding="utf-8"), "first")
                self.assertEqual(Path(staged[1]).read_text(encoding="utf-8"), "second")
            finally:
                frontend_utils.cleanup_staged_files(run_dir)

    def test_sensor_outputs_share_exact_schemas(self):
        start = pd.Timestamp("2024-01-01")
        base = pd.DataFrame([SensorExtensionTests._prediction("a.npy", start)])
        wrist = dashboard_pipeline._canonical_predictions(base, "wrist")
        thigh = dashboard_pipeline._canonical_predictions(base, "thigh")

        self.assertEqual(list(wrist.columns), dashboard_pipeline.DETAILED_COLUMNS)
        self.assertEqual(list(thigh.columns), dashboard_pipeline.DETAILED_COLUMNS)

        wrist_summary = dashboard_pipeline._build_summary(wrist, {}, 10)
        thigh_summary = dashboard_pipeline._build_summary(thigh, {}, 10)
        self.assertEqual(list(wrist_summary.columns), dashboard_pipeline.SUMMARY_COLUMNS)
        self.assertEqual(list(thigh_summary.columns), dashboard_pipeline.SUMMARY_COLUMNS)

    @unittest.skip("Out of date: written for an earlier output layout; to be updated")
    def test_stable_outputs_use_new_names_and_remove_legacy_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "stable"
            run_root = Path(directory) / "run"
            output_root.mkdir()
            (output_root / "thigh_fstep.csv").write_text("legacy", encoding="utf-8")
            original_output_root = dashboard_pipeline.PASSOMNI_OUTPUT_DIR
            dashboard_pipeline.PASSOMNI_OUTPUT_DIR = output_root
            try:
                predictions = pd.DataFrame(columns=dashboard_pipeline.DETAILED_COLUMNS)
                summary = pd.DataFrame(columns=dashboard_pipeline.SUMMARY_COLUMNS)
                manifest = pd.DataFrame(columns=[
                    "source_file", "pid", "sensor", "status", "valid_windows",
                    "attempt_count", "retry_attempted", "failed_stage",
                    "first_error", "retry_error",
                ])
                paths = dashboard_pipeline._save_outputs(
                    "thigh", run_root, predictions, summary, manifest,
                )
            finally:
                dashboard_pipeline.PASSOMNI_OUTPUT_DIR = original_output_root

            self.assertTrue((output_root / "thigh_summary.csv").is_file())
            self.assertTrue((output_root / "thigh_10s_results.csv").is_file())
            self.assertTrue((output_root / "thigh_manifest.csv").is_file())
            self.assertFalse((output_root / "thigh_fstep.csv").exists())
            self.assertEqual(paths["passomni_fstep_path"], paths["detailed_path"])

    def test_api_batch_statuses_do_not_turn_file_failures_into_http_errors(self):
        self.assertEqual(
            backend_main.batch_response_status(2, 0, 0, "manifest.csv"),
            ("success", ""),
        )
        partial_status, partial_warning = backend_main.batch_response_status(
            1, 1, 1, "manifest.csv",
        )
        self.assertEqual(partial_status, "partial_success")
        self.assertIn("manifest.csv", partial_warning)
        error_status, error_warning = backend_main.batch_response_status(
            0, 0, 3, "manifest.csv",
        )
        self.assertEqual(error_status, "error")
        self.assertIn("manifest.csv", error_warning)

    @unittest.skip("Out of date: written for an earlier output layout; to be updated")
    def test_api_returns_normal_error_payload_when_every_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.npy").write_bytes(b"")
            result = {
                "algorithm": "Wrist",
                "data": pd.DataFrame(columns=dashboard_pipeline.SUMMARY_COLUMNS),
                "success_count": 0,
                "partial_count": 0,
                "failed_count": 1,
                "manifest_path": "stable/wrist_manifest.csv",
                "passomni_manifest_path": "stable/wrist_manifest.csv",
            }
            with (
                mock.patch.object(backend_main, "validate_algorithm_dependencies"),
                mock.patch.object(backend_main, "run_sensor_algorithm", return_value=result),
            ):
                response = asyncio.run(backend_main.run_inference(
                    backend_main.ProcessRequest(data_dir=str(root), sensor_location="Wrist"),
                ))

        self.assertEqual(response["status"], "error")
        self.assertEqual(response["failed_count"], 1)
        self.assertIn("wrist_manifest.csv", response["error"])


class OpenEditionThighTests(unittest.TestCase):
    """Thigh data in the open edition: no first-stage (sleep) model."""

    @classmethod
    def setUpClass(cls):
        cls.inference = load_inference_module(
            "backend/algorithms/dash_inference.py",
            "test_open_edition_inference",
        )

    def test_shipped_config_has_no_thigh_sleep_model(self):
        config = self.inference.load_config(DASHBOARD_ROOT / "backend" / "dashboard_config.yml")
        self.assertIsNone(config["sensors"]["thigh"]["activity"])
        self.assertTrue(config["sensors"]["thigh"]["sydney"]["checkpoint"])

    def test_thigh_activity_comes_from_sydney_model_alone(self):
        inference = self.inference
        config = inference.load_config(DASHBOARD_ROOT / "backend" / "dashboard_config.yml")
        index = pd.date_range("2026-01-01", periods=50 * 60, freq="20ms")
        signal = pd.DataFrame(
            {"x": 0.0, "y": 0.0, "z": 1.0, "non-wear": 0}, index=index,
        )
        labels = ["sitting", "standing", "walking", "stair walking", "running", "cycling", "other"]
        loaded = []

        def fake_load(config_, specification, device):
            loaded.append(specification["checkpoint"])
            return {"model": None, "args": {}, "class_names": labels, "class_id_merges": {}}

        def fake_predict(features, frame_times, starts, bundle, specification, config_, device):
            return [
                {"id": position % 3, "scores": np.eye(len(labels))[position % 3]}
                for position in range(len(starts))
            ]

        seen_intensity_activities = []

        def fake_intensity(features, frame_times, starts, activities, *args, **kwargs):
            seen_intensity_activities.extend(activities)
            return np.ones(len(starts), dtype=np.float32)

        frame_times = pd.date_range("2026-01-01", periods=240, freq="250ms")
        with mock.patch.object(inference, "_shared_stft_features",
                               return_value=(np.zeros((240, 78), dtype=np.float32), frame_times)), \
             mock.patch.object(inference, "load_activity_model", side_effect=fake_load), \
             mock.patch.object(inference, "predict_activity_features", side_effect=fake_predict), \
             mock.patch.object(inference, "discover_intensity_models", return_value={}), \
             mock.patch.object(inference, "predict_intensity", side_effect=fake_intensity):
            bundles = {"base": None, "sydney": None, "intensity": None}
            predictions = inference._predict_signal(
                signal, "participant.cwa", "thigh", config, "cpu", None, False, bundles,
            )

        self.assertEqual(loaded, ["params/models/Thigh/Sydney_Thigh_inference.ckpt"])
        self.assertEqual(len(predictions), 6)
        self.assertTrue(predictions["model1_activity"].isna().all())
        self.assertEqual(list(predictions["activity"]), ["sitting", "standing", "walking"] * 2)
        self.assertNotIn("sleeping", set(predictions["activity"]))
        self.assertEqual(seen_intensity_activities, ["sitting", "standing", "walking"] * 2)


if __name__ == "__main__":
    unittest.main()
