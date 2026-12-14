"""Small, configuration-driven dashboard inference pipeline."""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
from collections import defaultdict
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path

import actipy
import numpy as np
import pandas as pd
import torch
import yaml

import models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_SUFFIXES = (".cwa", ".gt3x", ".csv", ".csv.gz", ".npy", ".npz", ".bin")
PREDICTION_COLUMNS = [
    "source_file", "pid", "start_time", "end_time",
    "model1_activity_id", "model1_activity",
    "model2_activity",
    "activity", "non-wear", "intensity_activity", "intensity",
]
MANIFEST_COLUMNS = [
    "source_file", "pid", "sensor", "status", "valid_windows",
    "attempt_count", "retry_attempted", "failed_stage",
    "first_error", "retry_error",
]


def resolve_device(device="cuda:0"):
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        print(f"CUDA is unavailable; using CPU instead of {resolved}.")
        resolved = torch.device("cpu")
    return resolved


def load_config(config_path=None):
    path = Path(config_path or PROJECT_ROOT / "dashboard_config.yml").expanduser().resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Configuration must be inside {PROJECT_ROOT}: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["_root"] = path.parent
    return config


def _config_path(config, value):
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else config["_root"] / path).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Configured path must be inside {PROJECT_ROOT}: {path}")
    return path


def _is_supported(path):
    return str(path).lower().endswith(SUPPORTED_SUFFIXES)


def resolve_datafiles(datafile):
    """Resolve one input file or every supported file below a folder."""
    if isinstance(datafile, (str, os.PathLike)):
        text = str(datafile)
        path = Path(text).expanduser()
        if path.is_dir():
            files = [item for item in path.rglob("*") if item.is_file() and _is_supported(item)]
        elif any(char in text for char in "*?["):
            files = [Path(item) for item in glob.glob(text) if _is_supported(item)]
        else:
            files = [path] if path.is_file() and _is_supported(path) else []
    else:
        files = [Path(item).expanduser() for item in datafile]
        files = [item for item in files if item.is_file() and _is_supported(item)]
    if not files:
        raise FileNotFoundError(f"No supported input files found from {datafile!r}")
    return sorted((item.resolve() for item in files), key=str)


def _source_stem(path):
    name = Path(path).name
    return name[:-7] if name.lower().endswith(".csv.gz") else Path(name).stem


def _source_cache_key(path):
    """Return a collision-resistant key for files with the same basename."""
    source = str(Path(path).resolve())
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
    return f"{_source_stem(path)}_{digest}"


def _column_key(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _datetime_index(values, sample_rate):
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.number):
        scale = float(np.nanmedian(np.abs(values))) if len(values) else 0.0
        unit = "ns" if scale > 1e17 else "us" if scale > 1e14 else "ms" if scale > 1e11 else "s"
        index = pd.to_datetime(values, unit=unit, errors="coerce")
    else:
        index = pd.to_datetime(values, errors="coerce")
    if pd.isna(index).any():
        raise ValueError("Timestamp values could not be parsed")
    return pd.DatetimeIndex(index)


def _synthetic_index(length, sample_rate):
    step = pd.Timedelta(seconds=1 / float(sample_rate))
    return pd.date_range("1970-01-01", periods=length, freq=step)


def _xyz_frame(frame, sample_rate, timestamps=None, dropna=True):
    aliases = {_column_key(column): column for column in frame.columns}
    axis_aliases = {
        "x": ("x", "acc_x", "accel_x"),
        "y": ("y", "acc_y", "accel_y"),
        "z": ("z", "acc_z", "accel_z"),
    }
    columns = {
        axis: next((aliases[name] for name in names if name in aliases), None)
        for axis, names in axis_aliases.items()
    }
    if any(value is None for value in columns.values()):
        raise ValueError(f"Could not find x/y/z columns in {list(frame.columns)}")

    if timestamps is None:
        time_column = next(
            (aliases[name] for name in ("time", "timestamp", "datetime", "date_time") if name in aliases),
            None,
        )
        timestamps = frame[time_column].to_numpy() if time_column else None
    index = _datetime_index(timestamps, sample_rate) if timestamps is not None else _synthetic_index(len(frame), sample_rate)
    signal = pd.DataFrame(
        {axis: pd.to_numeric(frame[column], errors="coerce").to_numpy() for axis, column in columns.items()},
        index=index,
    )
    nonwear_column = next((aliases[name] for name in ("non_wear", "nonwear") if name in aliases), None)
    if nonwear_column is not None:
        signal["non-wear"] = pd.to_numeric(frame[nonwear_column], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    if dropna:
        signal = signal.dropna(subset=["x", "y", "z"])
    return signal.sort_index().loc[lambda value: ~value.index.duplicated()]


def _array_frame(array, sample_rate, timestamps=None):
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"Acceleration array must be two-dimensional, got {array.shape}")
    if array.shape[1] != 3 and array.shape[0] == 3:
        array = array.T
    if array.shape[1] != 3:
        raise ValueError(f"Acceleration array must have three axes, got {array.shape}")
    index = _datetime_index(timestamps, sample_rate) if timestamps is not None else _synthetic_index(len(array), sample_rate)
    return pd.DataFrame(array.astype(np.float32), index=index, columns=["x", "y", "z"])


def _csv_settings(path, config):
    """Resolve the default CSV style and at most one filename-based override."""
    settings = config.get("csv", {})
    if not isinstance(settings, dict):
        raise ValueError("csv must be a mapping of input format settings and styles")
    format_keys = {"input_type", "scale", "offset", "bit_depth", "range_g", "sample_rate", "time_format"}
    allowed = format_keys | {"styles"}
    if set(settings) - allowed:
        raise ValueError(f"Unknown csv settings: {sorted(set(settings) - allowed)}")
    resolved = {
        "input_type": "auto", "scale": None, "offset": None,
        "bit_depth": None, "range_g": None, "sample_rate": None, "time_format": "auto",
    }
    resolved.update({key: value for key, value in settings.items() if key != "styles"})
    styles = settings.get("styles", [])
    if not isinstance(styles, list):
        raise ValueError("csv.styles must be a list of filename-pattern settings")
    matches = []
    for style in styles:
        if not isinstance(style, dict) or set(style) - (format_keys | {"pattern"}):
            raise ValueError(
                "Each CSV style must contain pattern and optional input_type, "
                "scale, offset, bit_depth, range_g, sample_rate, time_format"
            )
        pattern = style.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("Each CSV style requires a non-empty filename pattern")
        if fnmatchcase(Path(path).name.lower(), pattern.lower()):
            matches.append(style)
    if len(matches) > 1:
        raise ValueError(f"Multiple CSV styles match {Path(path).name}: {[item['pattern'] for item in matches]}")
    resolved["style"] = "default"
    if matches:
        resolved.update({key: value for key, value in matches[0].items() if key != "pattern"})
        resolved["style"] = matches[0]["pattern"]
    return resolved


@lru_cache(maxsize=1)
def _load_csv_tools():
    """Load the adjacent CSV helper for both package and file-based entry points."""
    import importlib.util

    source = Path(__file__).with_name("activpal_csv.py")
    spec = importlib.util.spec_from_file_location("_passomni_activpal_csv", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _csv_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"csv.{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"csv.{name} must be a finite number") from None
    if not np.isfinite(number):
        raise ValueError(f"csv.{name} must be a finite number")
    return number


def _csv_signal_to_g(signal, settings, sample_rate=100):
    """Convert CSV axes using the supplied activPAL inference and midpoint rules."""
    input_type = str(settings["input_type"]).strip().lower()
    if input_type not in {"auto", "integer", "numeric"}:
        raise ValueError("csv.input_type must be 'auto', 'integer' or 'numeric'")
    axes = ["x", "y", "z"]
    values = signal[axes].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("CSV acceleration contains infinite values")
    finite = values[np.isfinite(values)]
    is_integer = bool(finite.size and np.equal(finite, np.trunc(finite)).all())
    detected_type = "integer" if is_integer else "numeric"
    if input_type == "integer" and finite.size and not is_integer:
        raise ValueError("csv.input_type is 'integer', but CSV acceleration contains fractional values")
    resolved_type = detected_type if input_type == "auto" else input_type
    if input_type == "auto" and signal.attrs.get("csv_axes_in_g"):
        resolved_type = "numeric"

    offset = settings["offset"]
    scale = settings["scale"]
    bit_depth = range_g = None
    trials = []
    bits_inferred = range_inferred = range_fallback = False
    conversion = "explicit_scale" if scale is not None else "numeric_g"
    if scale is None and resolved_type == "integer":
        if offset is not None and settings["range_g"] is None:
            raise ValueError("A custom csv.offset requires an explicit csv.range_g or csv.scale")
        bit_depth, range_g, trials = _load_csv_tools().infer_settings(
            values, sample_rate, bits=settings["bit_depth"], rng=settings["range_g"],
        )
        # Match the supplied converter: half-count midpoint, without output rounding.
        midpoint = (2 ** bit_depth - 1) / 2.0
        scale = 2 ** bit_depth / (2.0 * range_g)
        offset = midpoint if offset is None else offset
        conversion = "unsigned_integer_range"
        bits_inferred = settings["bit_depth"] is None
        range_inferred = settings["range_g"] is None
        range_fallback = range_inferred and not any(
            np.isfinite(vm) and vm > 0 for _rng, vm, _count in trials
        )
    offset = 0.0 if offset is None else _csv_number(offset, "offset")
    if scale is None:
        if offset != 0:
            raise ValueError("CSV numeric input with a nonzero csv.offset requires csv.scale")
        scale = 1.0
    scale = _csv_number(scale, "scale")
    if scale <= 0:
        raise ValueError("csv.scale must be positive (raw units per g)")

    # Preserve missing samples and non-wear flags; only XYZ changes units.
    with np.errstate(over="ignore", invalid="ignore"):
        values = (values - offset) / scale
    if np.isinf(values).any():
        raise ValueError("CSV conversion to g overflowed; check csv.scale and csv.offset")
    signal[axes] = values
    return signal, {
        "csv_input_type": resolved_type,
        "csv_detected_type": detected_type,
        "csv_scale": scale,
        "csv_offset": offset,
        "csv_bit_depth": bit_depth,
        "csv_range_g": range_g,
        "csv_conversion": conversion,
        "csv_bit_depth_inferred": bits_inferred,
        "csv_range_g_inferred": range_inferred,
        "csv_range_fallback": range_fallback,
        "csv_conversion_trials": [
            {
                "range_g": float(rng),
                "median_still_magnitude_g": float(vm) if np.isfinite(vm) else None,
                "still_window_count": int(count),
            }
            for rng, vm, count in trials
        ],
        "csv_style": settings["style"],
        "acceleration_unit": "g",
    }


def _read_csv_signal(path, settings, input_sample_rate):
    """Read CSV layout and timestamps before unit conversion or duplicate removal."""
    csv_tools = _load_csv_tools()
    frame = csv_tools.read_activpal_csv(path)
    time_format = str(settings["time_format"]).strip().lower()
    if time_format not in {"auto", "excel", "unix"}:
        raise ValueError("csv.time_format must be 'auto', 'excel' or 'unix'")
    sample_rate = settings["sample_rate"]
    if sample_rate is not None:
        sample_rate = _csv_number(sample_rate, "sample_rate")
        if sample_rate <= 0:
            raise ValueError("csv.sample_rate must be positive")
    estimate = np.nan
    if "Time" in frame:
        timestamps = frame["Time"]
        numeric = pd.to_numeric(timestamps, errors="coerce")
        if time_format == "unix" and not numeric.notna().all():
            raise ValueError("csv.time_format 'unix' requires numeric timestamps")
        if len(numeric) and numeric.notna().all():
            # Auto recognizes modern Excel dates; explicit settings resolve overlap.
            is_excel = time_format == "excel" or (
                time_format == "auto" and numeric.between(20000, 100000).all()
            )
            if not is_excel:
                timestamps = _datetime_index(numeric.to_numpy(), input_sample_rate)
        timestamps, sample_rate, estimate = csv_tools.parse_time(
            timestamps, len(frame), fs=sample_rate,
        )
    else:
        sample_rate = input_sample_rate if sample_rate is None else sample_rate
        sample_rate = _csv_number(sample_rate, "sample_rate")
        if sample_rate <= 0:
            raise ValueError("CSV sampling rate must be positive")
        timestamps = _synthetic_index(len(frame), sample_rate)
    signal = _xyz_frame(frame, sample_rate, timestamps=timestamps, dropna=False)
    signal.attrs["csv_axes_in_g"] = bool(frame.attrs.get("csv_axes_in_g"))
    signal, info = _csv_signal_to_g(signal, settings, sample_rate=sample_rate)
    info.update({
        "source_format": ".csv.gz" if path.name.lower().endswith(".csv.gz") else ".csv",
        "source_file": str(path),
        "SampleRate": sample_rate,
        "csv_sample_rate_estimate": float(estimate) if np.isfinite(estimate) else None,
    })
    return signal, info


def read_sensor_file(path, input_sample_rate=100, config=None, config_path=None):
    """Read one supported sensor file and return its XYZ signal and metadata."""
    config = config or load_config(config_path)
    path = Path(path)
    lower = path.name.lower()
    if lower.endswith(".datx"):
        raise ValueError(
            "activPAL .datx files are not supported in the open edition of PASSomni. "
            "Export the recording to CSV with the activPAL software and analyse the CSV file."
        )
    if lower.endswith(".gt3x"):
        import importlib.util
        reader_path = Path(__file__).with_name("gt3x_reader.py")
        spec = importlib.util.spec_from_file_location("_passomni_gt3x_reader", reader_path)
        gt3x_reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gt3x_reader)
        settings = config["preprocessing"]
        signal, info = gt3x_reader.read_gt3x(
            path, config["_root"] / "algorithms" / "gt3x_java",
            detect_nonwear=settings["detect_nonwear"],
            flag_nonwear_kwargs={
                "patience": settings["nonwear_patience"],
                "window": settings["nonwear_window"],
                "stdtol": settings["nonwear_stdtol"],
            },
        )
        return _xyz_frame(signal.reset_index(), input_sample_rate, signal.index, dropna=False), info
    if lower.endswith((".cwa", ".gt3x", ".bin")):
        settings = config["preprocessing"]
        signal, info = actipy.read_device(
            str(path),
            lowpass_hz=None,
            calibrate_gravity=False,
            detect_nonwear=settings["detect_nonwear"],
            resample_hz=None,
            flag_nonwear_kwargs={
                "patience": settings["nonwear_patience"],
                "window": settings["nonwear_window"],
                "stdtol": settings["nonwear_stdtol"],
            },
            verbose=False,
        )
        return _xyz_frame(signal.reset_index(), input_sample_rate, signal.index, dropna=False), info
    if lower.endswith((".csv", ".csv.gz")):
        settings = _csv_settings(path, config)
        return _read_csv_signal(path, settings, input_sample_rate)
    if lower.endswith(".npy"):
        signal = _array_frame(np.load(path), input_sample_rate)
        return signal, {"source_format": ".npy", "source_file": str(path)}

    archive = np.load(path, allow_pickle=True)
    data = next((archive[key] for key in ("data", "acc", "acceleration") if key in archive), None)
    if data is None and all(key in archive for key in ("x", "y", "z")):
        data = np.column_stack([archive["x"], archive["y"], archive["z"]])
    if data is None:
        raise ValueError(f"No acceleration array found in {path.name}")
    timestamps = next((archive[key] for key in ("time", "timestamp", "timestamps") if key in archive), None)
    signal = _array_frame(data, input_sample_rate, timestamps)
    archive.close()
    return signal, {"source_format": ".npz", "source_file": str(path)}


def read_input_file(path, input_sample_rate=100):
    """Backward-compatible signal-only reader."""
    return read_sensor_file(path, input_sample_rate)[0]


def nonwear_index(signal):
    """Return a timestamp-indexed flag: 1 where XYZ is NA, otherwise 0."""
    return signal[["x", "y", "z"]].isna().any(axis=1).astype(np.int8).rename("non-wear")


def _resample_signal(signal, sample_rate):
    if len(signal) < 2:
        return signal.copy()
    source_ns = signal.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    step_ns = int(round(1e9 / float(sample_rate)))
    differences = np.diff(source_ns)
    source_step = np.median(differences[differences > 0])
    if np.isclose(source_step, step_ns, rtol=0.01):
        return signal.copy()
    boundaries = np.flatnonzero(differences > 5 * source_step) + 1
    axis_values = {
        axis: signal[axis].to_numpy(dtype=np.float64)
        for axis in ("x", "y", "z")
    }
    frames = []
    for left, right in zip(np.r_[0, boundaries], np.r_[boundaries, len(signal)]):
        segment_ns = source_ns[left:right]
        grid_ns = np.arange(segment_ns[0], segment_ns[-1] + 1, step_ns, dtype=np.int64)
        values = {
            axis: np.interp(grid_ns, segment_ns, axis_values[axis][left:right])
            for axis in ("x", "y", "z")
        }
        if "non-wear" in signal:
            flags = signal["non-wear"].to_numpy(dtype=np.int8)[left:right]
            values["non-wear"] = (np.interp(grid_ns, segment_ns, flags) >= 0.5).astype(np.int8)
        frames.append(pd.DataFrame(values, index=pd.to_datetime(grid_ns, unit="ns"), dtype=np.float32))
    result = pd.concat(frames)
    if "non-wear" in result:
        result["non-wear"] = result["non-wear"].astype(np.int8)
    return result


def process_signal(
    signal, input_sample_rate=100, config=None, config_path=None, detect_nonwear=None,
):
    """Run ActiPy processing and return the processed XYZ signal and info."""
    if signal.empty:
        raise ValueError("Cannot preprocess an empty acceleration signal (0 samples)")
    if config is None:
        config = load_config(config_path)
    settings = config["preprocessing"]
    signal = signal.copy()
    signal.index.name = "time"
    kwargs = {
        "sample_rate": input_sample_rate,
        "lowpass_hz": settings["lowpass_hz"],
        "calibrate_gravity": settings["calibrate_gravity"],
        "detect_nonwear": settings["detect_nonwear"] if detect_nonwear is None else detect_nonwear,
        "resample_hz": settings["actipy_resample_rate"],
        "start_first_complete_minute": False,
        "flag_nonwear_kwargs": {
            "patience": settings["nonwear_patience"],
            "window": settings["nonwear_window"],
            "stdtol": settings["nonwear_stdtol"],
        },
        "verbose": False,
    }
    try:
        processed, process_info = actipy.process(signal[["x", "y", "z"]], **kwargs)
    except Exception as error:
        if not kwargs["calibrate_gravity"] or "calibr" not in str(error).lower():
            raise
        print(f"ActiPy calibration was skipped: {error}")
        kwargs["calibrate_gravity"] = False
        processed, process_info = actipy.process(signal[["x", "y", "z"]], **kwargs)
    processed["non-wear"] = nonwear_index(processed)
    processed[["x", "y", "z"]] = processed[["x", "y", "z"]].fillna(0)
    processed = _resample_signal(
        processed[["x", "y", "z", "non-wear"]].sort_index(),
        float(config["stft"]["sample_rate"]),
    )
    return processed, process_info


def preprocess_file(
    path, input_sample_rate=100, config_path=None, config=None, reader_info_callback=None,
):
    """Read and process a sensor file, preserving both ActiPy info objects."""
    config = config or load_config(config_path)
    signal, read_info = read_sensor_file(path, input_sample_rate, config=config)
    if reader_info_callback is not None:
        reader_info_callback(read_info)
    if signal.empty:
        raise ValueError(
            f"No acceleration samples decoded from {path}; "
            "the input file is empty or contains no usable acceleration records"
        )
    sample_rate = read_info.get("SampleRate", input_sample_rate)
    already_flagged = "NonwearTime(days)" in read_info
    signal, process_info = process_signal(
        signal, sample_rate, config=config, detect_nonwear=not already_flagged,
    )
    return signal, {"read": read_info, "process": process_info}


def preprocess_with_actipy(signal, input_sample_rate, config):
    """Backward-compatible signal-only preprocessing helper."""
    return process_signal(signal, input_sample_rate, config=config)[0]


def make_windows(signal, sample_rate, window_seconds):
    view = _resample_signal(signal, sample_rate)
    expected = int(round(sample_rate * window_seconds))
    index_ns = view.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    step_ns = int(round(1e9 / float(sample_rate)))
    boundaries = np.flatnonzero(np.diff(index_ns) > 1.5 * step_ns) + 1
    window_arrays, window_starts = [], []
    for left, right in zip(np.r_[0, boundaries], np.r_[boundaries, len(view)]):
        count = (right - left) // expected
        if not count:
            continue
        right = left + count * expected
        values = view.iloc[left:right][["x", "y", "z"]].to_numpy(dtype=np.float32)
        window_arrays.append(values.reshape(count, expected, 3))
        window_starts.extend(view.index[left:right:expected])
    if not window_arrays:
        return np.empty((0, expected, 3), np.float32), pd.DatetimeIndex([])
    return np.concatenate(window_arrays), pd.DatetimeIndex(window_starts)


def make_window_starts(signal, sample_rate, window_seconds):
    """Return complete, gap-aware window starts without materializing XYZ windows."""
    view = _resample_signal(signal, sample_rate)
    expected = int(round(sample_rate * window_seconds))
    index_ns = view.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    step_ns = int(round(1e9 / float(sample_rate)))
    boundaries = np.flatnonzero(np.diff(index_ns) > 1.5 * step_ns) + 1
    starts = []
    for left, right in zip(np.r_[0, boundaries], np.r_[boundaries, len(view)]):
        count = (right - left) // expected
        if count:
            starts.extend(view.index[left:left + count * expected:expected])
    return pd.DatetimeIndex(starts)


def nonwear_for_windows(signal, starts, window_seconds):
    """Aggregate the sample-level non-wear index to aligned output windows."""
    if "non-wear" in signal:
        flags = signal["non-wear"].to_numpy(dtype=np.int8)
    else:
        flags = nonwear_index(signal).to_numpy(dtype=np.int8)
    index_ns = signal.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    starts_ns = starts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ends_ns = starts_ns + int(round(window_seconds * 1e9))
    left = np.searchsorted(index_ns, starts_ns, side="left")
    right = np.searchsorted(index_ns, ends_ns, side="left")
    cumulative = np.r_[0, np.cumsum(flags, dtype=np.int64)]
    return (cumulative[right] > cumulative[left]).astype(np.int8)


def _stft(array, n_fft, hop_length, device, batch_size=16):
    outputs = []
    window = torch.hann_window(n_fft, device=device)
    for start in range(0, len(array), batch_size):
        x = torch.tensor(array[start:start + batch_size], dtype=torch.float32, device=device)
        batch, samples, axes = x.shape
        x = x.permute(0, 2, 1).reshape(batch * axes, samples)
        value = torch.stft(
            x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
            window=window, center=False, return_complex=True,
        ).abs()
        value = value.reshape(batch, axes, value.shape[-2], value.shape[-1])
        outputs.append(value.permute(0, 3, 1, 2).reshape(batch, value.shape[-1], -1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def _segments(starts, window_seconds, segment_windows):
    if not len(starts):
        return []
    groups, current = [], []
    gap = pd.Timedelta(seconds=window_seconds)
    for index, timestamp in enumerate(starts):
        if current and (timestamp - starts[current[-1]] != gap or len(current) == segment_windows):
            groups.append(np.asarray(current))
            current = []
        current.append(index)
    if current:
        groups.append(np.asarray(current))
    return groups


def _load_normalization(config, specification):
    directory = _config_path(config, specification["normalization"])
    mean = np.loadtxt(directory / "mean.csv", dtype=np.float32).reshape(-1)
    std = np.loadtxt(directory / "std.csv", dtype=np.float32).reshape(-1)
    return mean, np.maximum(std, 1e-8)


def _frequency_taper(sample_rate, n_fft, start_hz, end_hz):
    frequencies = torch.fft.rfftfreq(n_fft, d=1 / float(sample_rate)).numpy()
    weights = np.ones_like(frequencies)
    transition = (frequencies > start_hz) & (frequencies < end_hz)
    weights[transition] = 0.5 * (1 + np.cos(np.pi * (frequencies[transition] - start_hz) / (end_hz - start_hz)))
    weights[frequencies >= end_hz] = 0
    return np.tile(weights, 3).astype(np.float32)


def _checkpoint_args(checkpoint):
    if checkpoint.get("format") == "dashboard_inference_v1":
        return dict(checkpoint.get("model_args") or {})
    hparams = checkpoint.get("hyper_parameters", {})
    return dict(hparams.get("args", hparams.get("algorithm_args", hparams)) or {})


def _resolved_output_schema(checkpoint, args, specification):
    """Resolve model Head IDs to final dashboard labels, including ID merges."""
    output_dim = args.get("output_dim")
    if output_dim is None:
        state_dict = checkpoint.get("state_dict", {})
        candidates = [
            value for key, value in state_dict.items()
            if "prediction_head" in key and key.endswith("out_layer.bias")
        ]
        if not candidates:
            candidates = [
                value for key, value in state_dict.items()
                if key.endswith("prediction_head.bias")
            ]
        if len(candidates) != 1:
            raise ValueError("Could not determine the activity model output dimension")
        output_dim = len(candidates[0])
    output_dim = int(output_dim)

    configured = list(specification["labels"])
    if output_dim == len(configured):
        return configured, {}

    extra = specification.get("extra_output") or {}
    if extra and output_dim == len(configured) + 1:
        extra_name = str(extra["name"])
        replacement = str(extra["replace"])
        if replacement not in configured:
            raise ValueError(
                f"Extra output replacement {replacement!r} is not in configured labels {configured}"
            )
        extra_index = len(configured)
        replacement_index = configured.index(replacement)
        return configured + [extra_name], {extra_index: replacement_index}

    saved = list(checkpoint.get("class_names") or args.get("class_names") or [])
    if len(saved) == output_dim:
        merges = {
            int(source): int(target)
            for source, target in (checkpoint.get("class_id_merges") or {}).items()
        }
        return saved, merges
    raise ValueError(
        f"Model output_dim={output_dim} cannot be reconciled with configured labels {configured}"
    )


def load_activity_checkpoint(
    checkpoint_path, specification, device="cpu", upstream_args_checkpoint=None,
):
    """Load either a compact dashboard checkpoint or a Lightning checkpoint."""
    if checkpoint_path is None:
        raise FileNotFoundError(f"Missing activity checkpoint: {checkpoint_path}")
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing activity checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    args = _checkpoint_args(checkpoint)
    if not args.get("upstream_args") and upstream_args_checkpoint:
        architecture_path = Path(upstream_args_checkpoint)
        architecture_checkpoint = torch.load(
            architecture_path, map_location="cpu", weights_only=False, mmap=True,
        )
        args["upstream_args"] = _checkpoint_args(architecture_checkpoint)["upstream_args"]
        del architecture_checkpoint
    state_dict = checkpoint["state_dict"]
    model_type = checkpoint.get("model_type")
    if model_type is None:
        model_type = "inference_multihead" if "prediction_head.weight" in state_dict else "downstream_mlp"
    if model_type == "inference_multihead":
        model = models.InferenceMultihead(args)
        ignored = ("criterion.",)
    elif model_type == "downstream_mlp":
        args.update(inference_from_checkpoint=True, random_weight_init=True, upstream_model_path=None)
        model = models.DownstreamMLP(args)
        ignored = ("criterion.", "metrics.", "val_metrics.", "test_metrics.")
    else:
        raise ValueError(f"Unsupported activity model_type {model_type!r} in {checkpoint_path.name}")
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    unexpected = [key for key in unexpected if not key.startswith(ignored)]
    if missing or unexpected:
        print(f"Checkpoint key differences for {checkpoint_path.name}: missing={missing}, unexpected={unexpected}")
    class_names, class_id_merges = _resolved_output_schema(checkpoint, args, specification)
    model.eval().requires_grad_(False).to(device)
    del checkpoint, state_dict
    gc.collect()
    return {
        "model": model, "args": args, "class_names": class_names,
        "class_id_merges": class_id_merges,
        "path": checkpoint_path, "model_type": model_type,
    }


def load_activity_model(config, specification, device):
    checkpoint_path = _config_path(config, specification["checkpoint"])
    architecture_path = _config_path(config, specification.get("upstream_args_checkpoint"))
    return load_activity_checkpoint(
        checkpoint_path, specification, device, upstream_args_checkpoint=architecture_path,
    )


def _activity_records(features, frame_times, starts, specification, config):
    """Slice the one shared STFT into the temporal groups expected by a model."""
    window_seconds = config["window_seconds"]
    groups = _segments(starts, window_seconds, int(specification["segment_windows"]))
    window_delta = pd.Timedelta(seconds=window_seconds)
    half_frame = pd.Timedelta(
        seconds=(int(config["stft"]["n_fft"]) - 1)
        / (2 * float(config["stft"]["sample_rate"])),
    )
    records = []
    for group in groups:
        group_start = starts[group[0]]
        group_end = starts[group[-1]] + window_delta
        left = frame_times.searchsorted(group_start, side="left")
        right = frame_times.searchsorted(group_end - half_frame, side="right")
        group_times = frame_times[left:right]
        group_features = features[left:right]
        slices = []
        for index in group:
            window_start = starts[index]
            window_left = group_times.searchsorted(window_start, side="left")
            window_right = group_times.searchsorted(window_start + window_delta, side="left")
            if window_right <= window_left:
                raise ValueError(f"Shared STFT has no frames for activity window {window_start}")
            slices.append((int(window_left), int(window_right)))
        records.append((group, group_features, slices))
    return records


def predict_activity_features(
    features, frame_times, starts, bundle, specification, config, device,
):
    mean, std = _load_normalization(config, specification)
    taper = None
    if specification.get("taper", False):
        taper_cfg = config["intensity"]["taper"]
        taper = _frequency_taper(
            config["stft"]["sample_rate"], config["stft"]["n_fft"],
            taper_cfg["start_hz"], taper_cfg["end_hz"],
        )
    records = _activity_records(features, frame_times, starts, specification, config)
    results = {}
    by_length = defaultdict(list)
    for record in records:
        by_length[len(record[1])].append(record)
    with torch.inference_mode():
        for same_length in by_length.values():
            for start in range(0, len(same_length), config["activity_batch_size"]):
                batch_records = same_length[start:start + config["activity_batch_size"]]
                features = np.stack([record[1] for record in batch_records])
                features = (features - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
                if taper is not None:
                    features *= taper.reshape(1, 1, -1)
                model_input = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(-1)
                output = bundle["model"](model_input)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                output = output.detach().cpu().numpy()
                for row, (group, _features, slices) in zip(output, batch_records):
                    for index, (left, right) in zip(group, slices):
                        scores = row[left:right]
                        frame_ids = scores.argmax(axis=-1)
                        for source_id, target_id in bundle["class_id_merges"].items():
                            frame_ids[frame_ids == source_id] = target_id
                        activity_id = int(np.bincount(frame_ids, minlength=scores.shape[-1]).argmax())
                        results[int(index)] = {"id": activity_id, "scores": scores.mean(axis=0)}
    return results


def _activity_key(name, aliases):
    key = "_".join(str(name).strip().lower().replace("-", " ").replace("_", " ").split())
    return aliases.get(key, key)


def replace_other_prediction(activity_id, scores, class_names):
    """Replace an ``other`` prediction with the best-scoring non-other class."""
    activity_id = int(activity_id)
    normalized_names = [str(name).strip().lower() for name in class_names]
    if normalized_names[activity_id] != "other":
        return activity_id
    for index in np.argsort(np.asarray(scores))[::-1]:
        if normalized_names[int(index)] != "other":
            return int(index)
    return activity_id


def _combine_activity_predictions(
    model1_names, model2_names, aliases, model2_scores=None,
    model2_class_names=None, sit_stand=None, sitting="sitting", standing="standing",
):
    """Fuse activity predictions, including Sydney's sitting/standing tie-break."""
    if len(model1_names) != len(model2_names):
        raise ValueError("Model 1 and Model 2 prediction counts differ")
    sit_stand_key = _activity_key(sit_stand, aliases) if sit_stand else None
    sitting_key = _activity_key(sitting, aliases)
    standing_key = _activity_key(standing, aliases)
    class_keys = (
        [_activity_key(name, aliases) for name in model2_class_names]
        if model2_class_names is not None else []
    )
    sitting_id = class_keys.index(sitting_key) if sitting_key in class_keys else None
    standing_id = class_keys.index(standing_key) if standing_key in class_keys else None

    combined = []
    for index, (model1, model2) in enumerate(zip(model1_names, model2_names)):
        if model1 is None:
            combined.append(model2)
            continue
        model1_key = _activity_key(model1, aliases)
        if (
            sit_stand_key is not None
            and model1_key == sit_stand_key
            and model2_scores is not None
            and sitting_id is not None
            and standing_id is not None
        ):
            scores = model2_scores[index]
            combined.append(sitting_key if scores[sitting_id] >= scores[standing_id] else standing_key)
        else:
            combined.append("sleeping" if model1_key == "sleeping" else model2)
    return combined


def discover_intensity_models(config, sensor, device):
    specification = config["sensors"][sensor]["intensity"]
    directory = _config_path(config, specification["directory"])
    aliases = config["activity_aliases"]
    discovered = {}
    for path in sorted(directory.glob("*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        activity = _activity_key(checkpoint.get("activity_name", path.stem), aliases)
        model_args = checkpoint["model_args"]
        model = models._MLP(**model_args)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval().requires_grad_(False).to(device)
        discovered[activity] = {
            "model": model,
            "feature_dim": int(checkpoint.get("feature_dim", model_args["input_dim"])),
            "unit": checkpoint.get("energy_unit", config["intensity"]["unit"]),
            "path": path,
        }
    return discovered


def _shared_stft_features(signal, config, device, cache_path, force):
    """Create the single raw STFT consumed by both activity models and intensity."""
    sample_rate = float(config["stft"]["sample_rate"])
    view = _resample_signal(signal, sample_rate)
    n_fft, hop = config["stft"]["n_fft"], config["stft"]["hop_length"]
    index_ns = view.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    step_ns = int(round(1e9 / sample_rate))
    boundaries = np.flatnonzero(np.diff(index_ns) > 1.5 * step_ns) + 1
    segments, time_parts = [], []
    for left, right in zip(np.r_[0, boundaries], np.r_[boundaries, len(view)]):
        if right - left < n_fft:
            continue
        segment = view.iloc[left:right]
        frame_count = 1 + (len(segment) - n_fft) // hop
        centers = np.arange(frame_count) * hop + (n_fft - 1) / 2
        segments.append(segment)
        time_parts.append(
            segment.index[0] + pd.to_timedelta(centers / sample_rate, unit="s")
        )
    if not segments:
        raise ValueError("No complete shared STFT frames available for inference")
    frame_times = pd.DatetimeIndex(np.concatenate([part.to_numpy() for part in time_parts]))
    if cache_path is not None and cache_path.exists() and not force:
        features = np.load(cache_path)
        if len(features) != len(frame_times):
            raise ValueError(f"Cached shared STFT does not match the processed signal: {cache_path}")
        return features, frame_times
    feature_parts = [
        _stft(
            segment[["x", "y", "z"]].to_numpy(dtype=np.float32)[None, ...],
            n_fft, hop, device, 1,
        )[0]
        for segment in segments
    ]
    features = np.concatenate(feature_parts)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, features)
    return features, frame_times


def predict_intensity(
    features, frame_times, starts, activities, models_by_activity,
    specification, config, device,
):
    mean, std = _load_normalization(config, specification)
    taper_cfg = config["intensity"]["taper"]
    taper = _frequency_taper(
        config["stft"]["sample_rate"], config["stft"]["n_fft"],
        taper_cfg["start_hz"], taper_cfg["end_hz"],
    )
    window_delta = pd.Timedelta(seconds=config["window_seconds"])
    raw = np.full(len(starts), np.nan, dtype=np.float32)
    grouped = defaultdict(list)
    for index, activity in enumerate(activities):
        if activity in models_by_activity:
            left = frame_times.searchsorted(starts[index])
            right = frame_times.searchsorted(starts[index] + window_delta)
            if right > left:
                grouped[activity].append((index, left, right))
    with torch.inference_mode():
        for activity, items in grouped.items():
            model = models_by_activity[activity]["model"]
            for index, left, right in items:
                value = (features[left:right] - mean) / std
                value *= taper
                prediction = model(torch.as_tensor(value, dtype=torch.float32, device=device))
                raw[index] = float(prediction.mean().cpu())
    reported = np.maximum(raw, 0) if config["intensity"]["clamp_nonnegative"] else raw.copy()
    positive = reported[reported > 0]
    if len(positive):
        reported[reported == 0] = positive.min()
    return reported


def _predict_signal(signal, source, sensor, config, device, cache_root, force, bundles):
    if "non-wear" not in signal or signal[["x", "y", "z"]].isna().any(axis=None):
        signal = signal.copy()
        detected = nonwear_index(signal)
        if "non-wear" in signal:
            signal["non-wear"] = np.maximum(signal["non-wear"].fillna(0), detected).astype(np.int8)
        else:
            signal["non-wear"] = detected
        signal[["x", "y", "z"]] = signal[["x", "y", "z"]].fillna(0)
    sensor_config = config["sensors"][sensor]
    aliases = config["activity_aliases"]
    activity_spec = sensor_config["activity"]
    stem = _source_cache_key(source)
    if str(source).lower().endswith((".csv", ".csv.gz")):
        # Unit changes must not reuse features computed from a different raw scale.
        csv_style = json.dumps(_csv_settings(source, config), sort_keys=True)
        digest = hashlib.sha256(csv_style.encode("utf-8")).hexdigest()[:12]
        stem = f"{stem}_csv_g_v3_{digest}"
    shared_rate = float(config["stft"]["sample_rate"])
    starts = make_window_starts(signal, shared_rate, config["window_seconds"])
    if not len(starts):
        raise ValueError("No complete activity windows after ActiPy preprocessing")
    shared_features, frame_times = _shared_stft_features(
        signal, config, device,
        cache_root / f"{stem}_shared_stft.npy" if cache_root is not None else None, force,
    )
    if (activity_spec or {}).get("checkpoint"):
        if bundles["base"] is None:
            bundles["base"] = load_activity_model(config, activity_spec, device)
        base = predict_activity_features(
            shared_features, frame_times, starts,
            bundles["base"], activity_spec, config, device,
        )
        class_names = list(bundles["base"]["class_names"])
        fallback_names = class_names.copy()
        for source_id, target_id in bundles["base"]["class_id_merges"].items():
            fallback_names[source_id] = fallback_names[target_id]
        base_ids = [
            replace_other_prediction(base[index]["id"], base[index]["scores"], fallback_names)
            for index in range(len(starts))
        ]
        base_names = [class_names[index] for index in base_ids]
    else:
        # No first-stage model configured (for example thigh in the open
        # edition, which has no sleep model): activity comes from the
        # second-stage model alone.
        activity_spec = {}
        base_ids = [None] * len(starts)
        base_names = [None] * len(starts)

    sydney_spec = sensor_config.get("sydney") or {}
    model2_ids = [None] * len(starts)
    model2_names = [None] * len(starts)
    model2_scores = [None] * len(starts)
    labels = []
    if sydney_spec.get("checkpoint"):
        if bundles["sydney"] is None:
            bundles["sydney"] = load_activity_model(config, sydney_spec, device)
        sydney = predict_activity_features(
            shared_features, frame_times, starts,
            bundles["sydney"], sydney_spec, config, device,
        )
        labels = list(bundles["sydney"]["class_names"])
        fallback_labels = labels.copy()
        for source_id, target_id in bundles["sydney"]["class_id_merges"].items():
            fallback_labels[source_id] = fallback_labels[target_id]
        model2_ids = [
            replace_other_prediction(sydney[index]["id"], sydney[index]["scores"], fallback_labels)
            for index in range(len(starts))
        ]
        model2_names = [labels[index] for index in model2_ids]
        model2_scores = [sydney[index]["scores"] for index in range(len(starts))]

    final_activities = _combine_activity_predictions(
        base_names, model2_names, aliases,
        model2_scores=model2_scores,
        model2_class_names=labels,
        sit_stand=activity_spec.get("sit_stand"),
        sitting=sydney_spec.get("sitting", "sitting"),
        standing=sydney_spec.get("standing", "standing"),
    )

    if bundles["intensity"] is None:
        bundles["intensity"] = discover_intensity_models(config, sensor, device)
    intensity_activities = [
        _activity_key(name, aliases) if name is not None else None
        for name in model2_names
    ]
    intensity = predict_intensity(
        shared_features, frame_times, starts, intensity_activities,
        bundles["intensity"], sensor_config["intensity"], config, device,
    )
    nonwear = nonwear_for_windows(signal, starts, config["window_seconds"])
    predictions = pd.DataFrame({
        "source_file": str(source), "pid": stem,
        "start_time": starts,
        "end_time": starts + pd.Timedelta(seconds=config["window_seconds"]),
        "model1_activity_id": base_ids,
        "model1_activity": base_names,
        "model2_activity": model2_names,
        "activity": final_activities,
        "non-wear": nonwear,
        "intensity_activity": model2_names,
        "intensity": intensity,
    })[PREDICTION_COLUMNS]
    return predictions.reset_index(drop=True)


def predict_processed_signal(
    signal,
    sensor="wrist",
    source_file="processed_signal",
    config_path=None,
    cache_dir=None,
    window_seconds=None,
    device="cuda:0",
    force=False,
):
    """Run model inference directly on an ActiPy-processed XYZ DataFrame."""
    config = load_config(config_path)
    window_seconds = float(config["window_seconds"] if window_seconds is None else window_seconds)
    if window_seconds not in (10.0, 30.0):
        raise ValueError("window_seconds must be 10 or 30")
    config["window_seconds"] = window_seconds
    sensor = sensor.lower()
    if sensor not in config["sensors"]:
        raise ValueError(f"Unknown sensor {sensor!r}; choose from {list(config['sensors'])}")
    cache_root = Path(cache_dir).expanduser() if cache_dir else _config_path(config, config["middle_dir"]) / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    bundles = {"base": None, "sydney": None, "intensity": None}
    return _predict_signal(
        signal, source_file, sensor, config, resolve_device(device),
        cache_root, force, bundles,
    )


def _summary(predictions, window_seconds):
    if predictions.empty:
        return pd.DataFrame(columns=[
            "source_file", "activity", "duration_sec", "duration_min",
            "intensity_mean", "valid_intensity_window_count",
        ])
    result = predictions.groupby(["source_file", "activity"], as_index=False).agg(
        window_count=("activity", "size"),
        intensity_mean=("intensity", "mean"),
        valid_intensity_window_count=("intensity", "count"),
    )
    result["duration_sec"] = result.pop("window_count") * window_seconds
    result["duration_min"] = result["duration_sec"] / 60
    return result[[
        "source_file", "activity", "duration_sec", "duration_min",
        "intensity_mean", "valid_intensity_window_count",
    ]]


def run_inference(
    datafile,
    sensor="wrist",
    config_path=None,
    middle_dir=None,
    output_dir=None,
    input_sample_rate=100,
    window_seconds=None,
    device="cuda:0",
    force=False,
    return_processed=False,
):
    """Run one file or every supported file in a folder.

    Folder input recursively discovers supported files. A sequence of files or
    a glob pattern is also accepted. Failed inputs are retried once after the
    first pass completes. The returned tables combine all successfully
    processed inputs. ``window_seconds`` can be 10 or 30; when omitted, the
    value in ``dashboard_config.yml`` is used. Set ``return_processed=True`` to
    also return each processed signal and info.
    """
    config = load_config(config_path)
    window_seconds = float(config["window_seconds"] if window_seconds is None else window_seconds)
    if window_seconds not in (10.0, 30.0):
        raise ValueError("window_seconds must be 10 or 30")
    config["window_seconds"] = window_seconds
    sensor = sensor.lower()
    if sensor not in config["sensors"]:
        raise ValueError(f"Unknown sensor {sensor!r}; choose from {list(config['sensors'])}")
    files = resolve_datafiles(datafile)
    device = resolve_device(device)
    middle_root = Path(middle_dir).expanduser() if middle_dir else _config_path(config, config["middle_dir"])
    output_root = Path(output_dir).expanduser() if output_dir else _config_path(config, config["output_dir"])
    middle_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root = middle_root / "cache"

    bundles = {"base": None, "sydney": None, "intensity": None}
    results_by_source, manifests_by_source, processed = {}, {}, {}

    def process_one(source, *, is_retry=False):
        source_key = str(source)
        cache_key = _source_cache_key(source)
        output_path = output_root / f"{cache_key}.csv"
        previous = manifests_by_source.get(source_key)
        manifest = {
            "source_file": source_key,
            "pid": _source_stem(source),
            "sensor": sensor,
            "status": "failed",
            "valid_windows": 0,
            "attempt_count": 2 if is_retry else 1,
            "retry_attempted": bool(is_retry),
            "failed_stage": "inference",
            "first_error": previous["first_error"] if previous else "",
            "retry_error": "",
        }
        try:
            action = "Retrying" if is_retry else "Processing"
            print(f"{action} {source.name} ({sensor})")
            signal, info = preprocess_file(source, input_sample_rate, config=config)
            file_rows = _predict_signal(
                signal,
                source,
                sensor,
                config,
                device,
                cache_root,
                force or is_retry,
                bundles,
            )
            file_rows.to_csv(output_path, index=False)
            results_by_source[source_key] = file_rows
            if return_processed:
                processed[source_key] = {"signal": signal, "info": info}
            manifest.update(
                status="success",
                valid_windows=len(file_rows),
                failed_stage="",
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"[:500]
            if is_retry:
                manifest["retry_error"] = message
            else:
                manifest["first_error"] = message
            results_by_source.pop(source_key, None)
            processed.pop(source_key, None)
            print(f"Failed {source.name}: {message}")
        manifests_by_source[source_key] = manifest

    for source in files:
        process_one(source)

    for source in files:
        if manifests_by_source[str(source)]["status"] != "success":
            process_one(source, is_retry=True)

    rows = [results_by_source[str(source)] for source in files if str(source) in results_by_source]
    manifest_rows = [manifests_by_source[str(source)] for source in files]
    predictions = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PREDICTION_COLUMNS)
    summary = _summary(predictions, config["window_seconds"])
    manifest = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    predictions.to_csv(output_root / "predictions.csv", index=False)
    summary.to_csv(output_root / "summary.csv", index=False)
    manifest.to_csv(output_root / "manifest.csv", index=False)
    if return_processed:
        return predictions, summary, manifest, processed
    return predictions, summary, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datafile",
        help="one supported input file, a folder containing inputs, or a glob pattern",
    )
    parser.add_argument("--sensor", choices=("wrist", "thigh"), default="wrist")
    parser.add_argument("--config-path")
    parser.add_argument("--middle-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--input-sample-rate", type=float, default=100)
    parser.add_argument("--window-seconds", type=int, choices=(10, 30))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    run_inference(**vars(arguments))
