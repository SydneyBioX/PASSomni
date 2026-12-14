import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.algorithms.sensor_extensions import apply_sensor_extensions
from backend.runtime_env import configure_runtime_environment
from backend.atomic_io import atomic_path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "dashboard_config.yml"
PASSOMNI_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "frontend" / "PASSomni_outputs"
WINDOW_SECONDS = 10

DETAILED_COLUMNS = [
    "source_file", "pid", "sensor", "start_time", "end_time",
    "model1_activity_id", "model1_activity", "model2_activity", "activity",
    "non-wear", "intensity_activity", "intensity", "activity_intensity",
    "kilojoules", "fstep_hz", "cadence_steps_per_min", "step_count",
]
SUMMARY_COLUMNS = [
    "source_file", "pid", "sensor", "activity", "duration_sec",
    "duration_min", "duration_hour", "intensity_mean",
    "activity_intensity_mean", "kilojoules_mean", "mean_kilojoules",
    "valid_intensity_window_count", "step_count", "cadence_steps_per_min",
    "total_steps", "StepsDayAvg", "steps_per_day", "total_steps_per_day",
    "CadencePeak1(steps/min)", "cadence_peak1_steps_per_min",
    "stepcount_error",
]


def _algorithm_source():
    source = Path(__file__).resolve().parent / "dash_inference.py"
    if not source.is_file():
        raise ImportError(f"Cannot find shared dashboard inference module at {source}")
    return source


def _load_models_alias():
    """Expose the application model definitions under upstream's `models` import."""
    source = Path(__file__).resolve().parent / "wrist" / "models.py"
    existing = sys.modules.get("models")
    existing_file = getattr(existing, "__file__", None)
    if existing_file and Path(existing_file).resolve() == source.resolve():
        return
    spec = importlib.util.spec_from_file_location("models", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dashboard model definitions from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["models"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if existing is None:
            sys.modules.pop("models", None)
        else:
            sys.modules["models"] = existing
        raise


def _load_dashboard_inference():
    configure_runtime_environment()
    _load_models_alias()
    source = _algorithm_source()
    module_name = "_passomni_shared_dashboard_inference"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dashboard inference module from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sensor_key(sensor):
    return str(sensor).strip().lower()


def _source_stem(path):
    name = Path(path).name
    return name[:-7] if name.lower().endswith(".csv.gz") else Path(name).stem


def _save_per_source_predictions(output_dir, predictions):
    """Write one detailed CSV per input, using the input basename as its name."""
    output_dir = Path(output_dir)
    grouped_outputs = []
    destinations = {}
    for source_file, rows in predictions.groupby("source_file", sort=False):
        output_name = f"{_source_stem(source_file)}.csv"
        collision_key = output_name.casefold()
        previous_source = destinations.get(collision_key)
        if previous_source is not None:
            raise ValueError(
                "Cannot create per-input result files because "
                f"{previous_source!r} and {source_file!r} both map to {output_name!r}."
            )
        destinations[collision_key] = str(source_file)
        grouped_outputs.append((output_name, rows))

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths = []
    expected_names = {output_name for output_name, _rows in grouped_outputs}
    for output_name, rows in grouped_outputs:
        destination = output_dir / output_name
        _atomic_to_csv(rows, destination)
        written_paths.append(str(destination))

    # The folder represents the latest batch, so remove CSVs left by an older run.
    for existing in output_dir.glob("*.csv"):
        if existing.name not in expected_names:
            existing.unlink()
    return written_paths


def _canonical_predictions(predictions, sensor):
    predictions = predictions.copy()
    if "pid" not in predictions.columns:
        predictions["pid"] = predictions["source_file"].map(_source_stem)
    predictions["sensor"] = sensor
    if "intensity" in predictions.columns:
        predictions["activity_intensity"] = predictions["intensity"]
        predictions["kilojoules"] = predictions["intensity"]
    for column in DETAILED_COLUMNS:
        if column not in predictions.columns:
            predictions[column] = np.nan
    return predictions[DETAILED_COLUMNS]


def _build_summary(predictions, metadata_by_source, window_seconds):
    if predictions.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    group_columns = ["source_file", "pid", "sensor", "activity"]
    summary = predictions.groupby(group_columns, as_index=False, sort=False).agg(
        window_count=("activity", "size"),
        intensity_mean=("intensity", "mean"),
        valid_intensity_window_count=("intensity", "count"),
        step_count=("step_count", lambda values: values.sum(min_count=1)),
        cadence_steps_per_min=("cadence_steps_per_min", "mean"),
    )
    summary["duration_sec"] = summary.pop("window_count") * float(window_seconds)
    summary["duration_min"] = summary["duration_sec"] / 60.0
    summary["duration_hour"] = summary["duration_sec"] / 3600.0
    summary["activity_intensity_mean"] = summary["intensity_mean"]
    summary["kilojoules_mean"] = summary["intensity_mean"]
    summary["mean_kilojoules"] = summary["intensity_mean"]

    source_rows = []
    for (source_file, pid, sensor), rows in predictions.groupby(
        ["source_file", "pid", "sensor"], sort=False, dropna=False,
    ):
        total_steps = rows["step_count"].sum(min_count=1)
        recording_days = max(len(rows) * float(window_seconds) / 86400.0, 1 / 86400.0)
        steps_per_day = total_steps / recording_days if pd.notna(total_steps) else np.nan
        metadata = metadata_by_source.get(str(source_file), {})
        total_steps = metadata.get("total_steps", total_steps)
        steps_per_day = metadata.get("steps_per_day", steps_per_day)
        steps_day_avg = metadata.get("StepsDayAvg", steps_per_day)
        source_rows.append({
            "source_file": source_file,
            "pid": pid,
            "sensor": sensor,
            "total_steps": total_steps,
            "StepsDayAvg": steps_day_avg,
            "steps_per_day": steps_per_day,
            "total_steps_per_day": metadata.get("total_steps_per_day", steps_per_day),
            "CadencePeak1(steps/min)": metadata.get("CadencePeak1(steps/min)", np.nan),
            "cadence_peak1_steps_per_min": metadata.get("cadence_peak1_steps_per_min", np.nan),
            "stepcount_error": metadata.get("stepcount_error", ""),
        })
    summary = summary.merge(
        pd.DataFrame(source_rows),
        on=["source_file", "pid", "sensor"],
        how="left",
    )
    for column in SUMMARY_COLUMNS:
        if column not in summary.columns:
            summary[column] = np.nan
    return summary[SUMMARY_COLUMNS]


def _atomic_to_csv(dataframe, destination):
    with atomic_path(destination) as temporary_path:
        dataframe.to_csv(temporary_path, index=False)


def _save_outputs(sensor, output_dir, predictions, summary, manifest):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.csv"
    summary_path = output_dir / "summary.csv"
    manifest_path = output_dir / "manifest.csv"

    predictions.to_csv(predictions_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    PASSOMNI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    latest_summary = PASSOMNI_OUTPUT_DIR / f"{sensor}_summary.csv"
    latest_detailed = PASSOMNI_OUTPUT_DIR / f"{sensor}_10s_results"
    latest_manifest = PASSOMNI_OUTPUT_DIR / f"{sensor}_manifest.csv"
    latest_detailed_paths = _save_per_source_predictions(latest_detailed, predictions)
    _atomic_to_csv(summary, latest_summary)
    _atomic_to_csv(manifest, latest_manifest)

    for legacy_name in (
        "fstep.csv", "wrist_fstep.csv", "thigh_fstep.csv", "wrist-info.json",
        f"{sensor}_10s_results.csv",
    ):
        (PASSOMNI_OUTPUT_DIR / legacy_name).unlink(missing_ok=True)

    return {
        "results_path": str(latest_detailed),
        "detailed_path": str(latest_detailed),
        "detailed_paths": latest_detailed_paths,
        "summary_path": str(latest_summary),
        "manifest_path": str(latest_manifest),
        "passomni_output_dir": str(PASSOMNI_OUTPUT_DIR),
        "passomni_summary_path": str(latest_summary),
        "passomni_10s_results_path": str(latest_detailed),
        "passomni_10s_results_paths": latest_detailed_paths,
        "passomni_fstep_path": str(latest_detailed),
        "passomni_fstep_paths": latest_detailed_paths,
        "passomni_manifest_path": str(latest_manifest),
        "passomni_info_paths": [],
    }


def run_completed_algorithm(context, sensor):
    sensor = _sensor_key(sensor)
    algorithm_name = sensor.title()
    output_dir = Path(context.output_root) / sensor
    middle_dir = Path(context.mid_dir)
    middle_dir.mkdir(parents=True, exist_ok=True)

    inference = _load_dashboard_inference()
    inference_kwargs = {
        "sensor": sensor,
        "config_path": CONFIG_PATH,
        "middle_dir": middle_dir,
        "output_dir": output_dir,
        "window_seconds": WINDOW_SECONDS,
    }
    if context.config.device:
        inference_kwargs["device"] = context.config.device

    predictions, summary, manifest, processed = inference.run_inference(
        context.data_dir, return_processed=True, **inference_kwargs,
    )

    config = inference.load_config(CONFIG_PATH)
    config["window_seconds"] = WINDOW_SECONDS
    device = inference.resolve_device(inference_kwargs.get("device", "cuda:0"))
    predictions, manifest, metadata_by_source = apply_sensor_extensions(
        sensor=sensor,
        predictions=predictions,
        summary=summary,
        manifest=manifest,
        processed=processed,
        middle_dir=middle_dir,
        output_dir=output_dir,
        inference=inference,
        config=config,
        device=device,
    )
    predictions = _canonical_predictions(predictions, sensor)
    summary = _build_summary(predictions, metadata_by_source, WINDOW_SECONDS)
    paths = _save_outputs(sensor, output_dir, predictions, summary, manifest)
    counts = manifest["status"].value_counts().to_dict()

    return {
        "algorithm": algorithm_name,
        "data": summary,
        "output_dir": str(output_dir),
        "predictions": predictions,
        "manifest": manifest,
        "success_count": int(counts.get("success", 0)),
        "partial_count": int(counts.get("partial", 0)),
        "failed_count": int(counts.get("failed", 0)),
        **paths,
    }
