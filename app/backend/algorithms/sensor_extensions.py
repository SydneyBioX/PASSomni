"""Application-only wrist and thigh extensions for the shared inference module."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backend.algorithms.thigh.FindCadenceN import FindCadenceN


BACKEND_ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS_ROOT = Path(__file__).resolve().parent
STEPCOUNT_MODEL_SOURCE = (
    BACKEND_ROOT / "params" / "models" / "stepcount" / "wrapped_ssl_model.joblib.lzma"
)


def _source_stem(path):
    name = Path(path).name
    return name[:-7] if name.lower().endswith(".csv.gz") else Path(name).stem


def _float_or_nan(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _load_stepcount_tools():
    algorithms_path = str(ALGORITHMS_ROOT)
    if algorithms_path not in sys.path:
        sys.path.insert(0, algorithms_path)
    from stepcount import utils as stepcount_utils
    from stepcount import wrapper as stepcount_wrapper

    return stepcount_utils, stepcount_wrapper


def _align_wrist_steps(rows, steps):
    """Align stepcount's 10-second bins to the activity output intervals."""
    rows = rows.copy()
    step_times = pd.DatetimeIndex(pd.to_datetime(steps.index))
    step_values = pd.to_numeric(steps, errors="coerce").to_numpy(dtype=np.float64)
    starts = pd.DatetimeIndex(pd.to_datetime(rows["start_time"]))
    ends = pd.DatetimeIndex(pd.to_datetime(rows["end_time"]))
    left = step_times.searchsorted(starts, side="left")
    right = step_times.searchsorted(ends, side="left")

    counts = np.full(len(rows), np.nan, dtype=np.float64)
    for index, (start_index, end_index) in enumerate(zip(left, right)):
        values = step_values[start_index:end_index]
        if np.isfinite(values).any():
            counts[index] = float(np.nansum(values))

    duration_seconds = (ends - starts).total_seconds().to_numpy(dtype=np.float64)
    rows["step_count"] = counts
    rows["fstep_hz"] = np.divide(
        counts,
        duration_seconds,
        out=np.full(len(rows), np.nan, dtype=np.float64),
        where=duration_seconds > 0,
    )
    rows["cadence_steps_per_min"] = rows["fstep_hz"] * 60.0
    return rows


def extend_wrist_source(source, rows, output_root, device, processed, inference):
    """Run wrist steps on the activity-preprocessed signal without rereading raw data."""
    if not STEPCOUNT_MODEL_SOURCE.exists():
        raise FileNotFoundError(f"Missing stepcount model: {STEPCOUNT_MODEL_SOURCE}")
    payload = processed.get(str(source))
    if payload is None:
        raise KeyError(f"Missing processed wrist signal for {source}")
    _, stepcount_wrapper = _load_stepcount_tools()
    step_model = stepcount_wrapper.load_model(
        str(STEPCOUNT_MODEL_SOURCE), "ssl", check_md5=False,
    )
    step_signal = inference._resample_signal(payload["signal"], step_model.sample_rate)
    del step_model
    data = step_signal[["x", "y", "z"]].copy()
    data.loc[step_signal["non-wear"].eq(1), :] = np.nan
    info_read = {"SourceFile": str(source)}
    basename = _source_stem(source)
    info, steps = stepcount_wrapper.process(
        data,
        info_read,
        output_folder=str(Path(output_root) / "stepcount"),
        model_file=str(STEPCOUNT_MODEL_SOURCE),
        basename=basename,
        model_type="ssl",
        pytorch_device=str(device),
        verbose=False,
        persist_outputs=False,
        return_steps=True,
    )
    if steps is None:
        raise ValueError(f"No usable wrist stepcount signal for {source}")

    steps_day_avg = _float_or_nan(info.get("StepsDayAvg"))
    cadence_peak1 = _float_or_nan(info.get("CadencePeak1(steps/min)"))
    metadata = {
        "total_steps": _float_or_nan(info.get("TotalSteps")),
        "StepsDayAvg": steps_day_avg,
        "steps_per_day": steps_day_avg,
        "total_steps_per_day": steps_day_avg,
        "CadencePeak1(steps/min)": cadence_peak1,
        "cadence_peak1_steps_per_min": cadence_peak1,
        "stepcount_error": "",
    }
    return _align_wrist_steps(rows, steps), metadata


def _cadence_activity_code(activity):
    key = "_".join(str(activity).strip().lower().replace("-", " ").split())
    return {
        "walking": 5,
        "running": 6,
        "stair_walking": 7,
        "other": 9,
    }.get(key, 0)


def _build_cadence_input(signal, rows, inference, config):
    sample_rate = int(config["sensors"]["thigh"].get("cadence_sample_rate", 20))
    view = inference._resample_signal(signal, sample_rate).dropna()
    if view.empty:
        return view[["x", "y", "z"]], sample_rate, np.array([], dtype=np.int64), pd.DatetimeIndex([])

    n_seconds = int(len(view) // sample_rate)
    if n_seconds < 2:
        empty = view.iloc[:0][["x", "y", "z"]]
        return empty, sample_rate, np.array([], dtype=np.int64), pd.DatetimeIndex([])

    view = view.iloc[:n_seconds * sample_rate]
    second_times = view.index[0] + pd.to_timedelta(np.arange(n_seconds), unit="s")
    sample_codes = np.zeros(len(view), dtype=np.int64)
    window_delta = pd.Timedelta(seconds=config["window_seconds"])
    for row in rows.itertuples(index=False):
        left = view.index.searchsorted(row.start_time)
        right = view.index.searchsorted(row.start_time + window_delta)
        if right > left:
            sample_codes[left:right] = _cadence_activity_code(row.activity)

    second_codes = sample_codes.reshape(n_seconds, sample_rate)
    activities = np.array(
        [np.bincount(values, minlength=10).argmax() for values in second_codes],
        dtype=np.int64,
    )
    return view[["x", "y", "z"]].copy(), sample_rate, activities, pd.DatetimeIndex(second_times)


def _add_cadence_from_signal(rows, signal, inference, config):
    """Add per-window thigh cadence directly from the shared processed signal."""
    cadence_input, sample_rate, activities, second_times = _build_cadence_input(
        signal, rows, inference, config,
    )
    if cadence_input.empty or not len(activities):
        cadence = np.array([], dtype=np.float32)
        second_times = pd.DatetimeIndex([])
    else:
        cadence = np.asarray(
            FindCadenceN(cadence_input[["x", "y", "z"]], activities, sample_rate),
            dtype=np.float32,
        )

    fstep_values, cadence_values, step_counts = [], [], []
    for row in rows.itertuples(index=False):
        left = second_times.searchsorted(row.start_time)
        right = second_times.searchsorted(row.end_time)
        window = cadence[left:right]
        active = window[np.isfinite(window) & (window > 0)]
        if len(active):
            fstep_values.append(float(np.mean(active)))
            cadence_values.append(float(np.mean(active) * 60))
            step_counts.append(float(np.sum(active)))
        else:
            fstep_values.append(0.0)
            cadence_values.append(0.0)
            step_counts.append(0.0)

    rows = rows.copy()
    rows["fstep_hz"] = fstep_values
    rows["cadence_steps_per_min"] = cadence_values
    rows["step_count"] = step_counts
    return rows


def extend_thigh_source(source_file, rows, processed, middle_dir, inference, config):
    """Add cadence to one source without allowing it to affect other files."""
    payload = processed.get(str(source_file))
    if payload is None:
        raise KeyError(f"Missing processed thigh signal for {source_file}")
    del middle_dir  # Compatibility argument; cadence needs no serialized signal.
    return _add_cadence_from_signal(rows, payload["signal"], inference, config)


def _blank_step_columns(rows):
    rows = rows.copy()
    for column in ("fstep_hz", "cadence_steps_per_min", "step_count"):
        if column not in rows.columns:
            rows[column] = np.nan
    return rows


def _append_error(existing, message):
    if not existing:
        return message
    return f"{existing} | {message}"[:500]


def apply_sensor_extensions(
    sensor, predictions, summary, manifest, processed, middle_dir, output_dir,
    inference, config, device,
):
    """Apply sensor-specific metrics per source, with one deferred retry."""
    del summary  # The caller rebuilds the canonical summary from final rows.
    manifest = manifest.copy()
    manifest_by_source = {
        str(row.source_file): row._asdict()
        for row in manifest.itertuples(index=False)
    }
    rows_by_source = {
        str(source_file): _blank_step_columns(rows)
        for source_file, rows in predictions.groupby("source_file", sort=False)
    }
    metadata_by_source = {}
    extension_failures = []
    stage = "wrist_stepcount" if sensor == "wrist" else "thigh_cadence"

    def extend_one(source_file, *, is_retry=False):
        record = manifest_by_source[source_file]
        base_rows = rows_by_source[source_file]
        try:
            if sensor == "wrist":
                extended, metadata = extend_wrist_source(
                    source_file, base_rows, output_dir, device, processed, inference,
                )
                metadata_by_source[source_file] = metadata
            else:
                if is_retry:
                    signal, info = inference.preprocess_file(
                        Path(source_file), config=config,
                    )
                    processed[source_file] = {"signal": signal, "info": info}
                extended = extend_thigh_source(
                    source_file,
                    base_rows,
                    processed,
                    middle_dir,
                    inference,
                    config,
                )
                metadata_by_source.pop(source_file, None)
            rows_by_source[source_file] = extended
            record["status"] = "success"
            record["failed_stage"] = ""
            if is_retry:
                record["attempt_count"] = max(int(record["attempt_count"]), 2)
                record["retry_attempted"] = True
                record["retry_error"] = ""
        except Exception as error:
            message = f"{type(error).__name__}: {error}"[:500]
            record["status"] = "partial"
            record["failed_stage"] = stage
            rows_by_source[source_file] = _blank_step_columns(base_rows)
            metadata_by_source[source_file] = {"stepcount_error": message}
            if is_retry:
                record["attempt_count"] = max(int(record["attempt_count"]), 2)
                record["retry_attempted"] = True
                record["retry_error"] = _append_error(record.get("retry_error", ""), message)
            else:
                record["first_error"] = _append_error(record.get("first_error", ""), message)
                extension_failures.append(source_file)
            print(f"{stage} unavailable for {Path(source_file).name}: {message}")

    eligible_sources = [
        str(row.source_file)
        for row in manifest.itertuples(index=False)
        if row.status == "success" and str(row.source_file) in rows_by_source
    ]
    for source_file in eligible_sources:
        extend_one(source_file)
    for source_file in extension_failures:
        extend_one(source_file, is_retry=True)

    parts = [
        rows_by_source[str(row.source_file)]
        for row in manifest.itertuples(index=False)
        if str(row.source_file) in rows_by_source
    ]
    final_predictions = (
        pd.concat(parts, ignore_index=True)
        if parts
        else _blank_step_columns(predictions.iloc[:0])
    )
    final_manifest = pd.DataFrame(
        [manifest_by_source[str(row.source_file)] for row in manifest.itertuples(index=False)],
        columns=manifest.columns,
    )
    return final_predictions, final_manifest, metadata_by_source
