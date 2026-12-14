"""Read activPAL CSV exports and infer integer-to-g settings from still periods.

The conversion and range scoring follow the user-supplied activpal_to_g.py
reference, including its half-count midpoint and 2/4/8 g range candidates.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


EXCEL_EPOCH = pd.Timestamp("1899-12-30")
CANDIDATE_RANGES = (2, 4, 8)


def _column_name(name):
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    for axis, number in zip("xyz", "123"):
        if key in {axis, f"{axis}_g", f"{axis}_axis", f"axis{number}",
                   f"acc_{axis}", f"accel_{axis}"}:
            return axis.upper()
    if key.startswith("time") or key in {"datetime", "date_time"}:
        return "Time"
    if "index" in key or "sample" in key:
        return "Index"
    return None


def read_activpal_csv(path):
    """Read plain/gzip CSV with optional BOM, separator hint and column header."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as handle:
        head = [handle.readline() for _ in range(5)]
    skip = next((i for i, line in enumerate(head) if line.strip()), None)
    if skip is None:
        raise ValueError(f"{path.name}: CSV is empty or contains no data")
    first = head[skip].strip()
    if first.lower().startswith("sep="):
        separator = first[4:].strip() or ","
        skip += 1
        if skip >= len(head) or not head[skip].strip():
            raise ValueError(f"{path.name}: no CSV header or data after sep= declaration")
        first = head[skip].strip()
    else:
        separator = ";" if first.count(";") > first.count(",") else ","
    if separator not in {",", ";"}:
        raise ValueError(f"{path.name}: CSV delimiter must be a comma or semicolon")
    first_cells = next(csv.reader([first], delimiter=separator))
    has_header = any(_column_name(cell) is not None for cell in first_cells)
    try:
        frame = pd.read_csv(
            path, sep=separator, skiprows=skip, header=0 if has_header else None,
            encoding="utf-8-sig", encoding_errors="replace", low_memory=False,
            compression="gzip" if path.name.lower().endswith(".gz") else None,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"{path.name}: could not read acceleration CSV: {error}") from error
    if not has_header:
        if frame.shape[1] not in (4, 5):
            raise ValueError(
                f"{path.name}: headerless CSV requires Time,X,Y,Z or Time,Index,X,Y,Z; "
                f"found {frame.shape[1]} columns"
            )
        frame.columns = ["Time", "Index", "X", "Y", "Z"] if frame.shape[1] == 5 else ["Time", "X", "Y", "Z"]
    rename = {column: _column_name(column) for column in frame.columns if _column_name(column) is not None}
    normalized = list(rename.values())
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{path.name}: multiple columns map to the same time, index or acceleration axis")
    axes_in_g = all(
        any(str(column).strip().lower() == f"{axis}_g" and target == axis.upper()
            for column, target in rename.items())
        for axis in "xyz"
    )
    frame = frame.rename(columns=rename)
    missing = {"X", "Y", "Z"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: could not find columns {sorted(missing)}; found {list(frame.columns)}")
    if frame.empty:
        raise ValueError(f"{path.name}: CSV contains no acceleration samples")
    frame.attrs["csv_axes_in_g"] = axes_in_g
    return frame


def _positive_number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number") from None
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def parse_time(time_col, n, fs=None):
    """Parse Excel/day-first timestamps and rebuild timestamps with coarse precision."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a non-negative sample count")
    if fs is not None:
        fs = _positive_number(fs, "fs")
    time_values = pd.Series(time_col).reset_index(drop=True)
    if len(time_values) != n:
        raise ValueError(f"Timestamp count {len(time_values)} does not match sample count {n}")
    if n == 0:
        return pd.Series(dtype="datetime64[ns]"), fs if fs is not None else 20, np.nan
    try:
        if pd.api.types.is_datetime64_any_dtype(time_values.dtype):
            timestamps = time_values.copy()
        else:
            numeric = pd.to_numeric(time_values, errors="coerce")
            if numeric.notna().mean() > 0.99:
                timestamps = pd.Series(EXCEL_EPOCH + pd.to_timedelta(numeric.to_numpy(), unit="D"))
            else:
                timestamps = pd.Series(pd.to_datetime(time_values, errors="coerce", dayfirst=True, format="mixed"))
                # ISO year-first dates must not be reinterpreted as year-day-month.
                year_first = time_values.astype("string").str.match(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}").fillna(False)
                if year_first.any():
                    timestamps.loc[year_first] = pd.to_datetime(
                        time_values.loc[year_first], errors="coerce", dayfirst=False, format="mixed",
                    )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"CSV timestamps could not be parsed: {error}") from error
    if timestamps.isna().any():
        raise ValueError("CSV timestamps contain missing or invalid values")
    try:
        differences = timestamps.diff().iloc[1:].dt.total_seconds()
        span_s = (timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds()
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("CSV timestamps must use a consistent datetime format and timezone") from error
    if (differences < 0).any():
        raise ValueError("CSV timestamps are reversed or out of order")
    fs_est = (n - 1) / span_s if span_s > 0 else np.nan
    if fs is None:
        if np.isfinite(fs_est) and fs_est > 0:
            rounded_rate = int(round(fs_est))
            fs = rounded_rate if rounded_rate > 0 else float(fs_est)
        else:
            fs = 20
    if timestamps.nunique() < 0.9 * n:
        timestamps = pd.Series(timestamps.iloc[0] + pd.to_timedelta(np.arange(n) / fs, unit="s"))
    return timestamps.reset_index(drop=True), fs, fs_est


def _bit_depth(bits):
    value = _positive_number(bits, "bits")
    if value not in (8, 10):
        raise ValueError("bits must be 8 or 10")
    return int(value)


def _dynamic_range(rng):
    value = _positive_number(rng, "rng")
    if value not in CANDIDATE_RANGES:
        raise ValueError("rng must be 2, 4 or 8 (the positive magnitude of a +/-g range)")
    return int(value)


def _xyz_array(values, name, allow_empty=False):
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric XYZ values") from error
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError(f"{name} must have shape (samples, 3); found {result.shape}")
    if not allow_empty and len(result) == 0:
        raise ValueError(f"{name} contains no acceleration samples")
    if np.isinf(result).any():
        raise ValueError(f"{name} contains infinite acceleration values")
    return result


def _validate_raw(raw, bits):
    finite = raw[np.isfinite(raw)]
    if finite.size and not np.equal(finite, np.trunc(finite)).all():
        raise ValueError("Raw acceleration must contain whole integer counts or NaN")
    if finite.size and (finite.min() < 0 or finite.max() > 2 ** bits - 1):
        raise ValueError(f"Raw unsigned {bits}-bit acceleration must be between 0 and {2 ** bits - 1}")
    return finite


def counts_to_g(raw, bits, rng):
    """Convert unsigned ADC counts using the reference half-count midpoint."""
    bits, rng = _bit_depth(bits), _dynamic_range(rng)
    raw = _xyz_array(raw, "raw")
    _validate_raw(raw, bits)
    midpoint = (2 ** bits - 1) / 2.0
    counts_per_g = 2 ** bits / (2.0 * rng)
    return (raw - midpoint) / counts_per_g


def still_windows(acc_g, fs, win_s=10, sd_thresh=0.013):
    """Return means of complete finite windows whose three axis SDs are small."""
    fs = _positive_number(fs, "fs")
    win_s = _positive_number(win_s, "win_s")
    sd_thresh = _positive_number(sd_thresh, "sd_thresh")
    acc_g = _xyz_array(acc_g, "acc_g", allow_empty=True)
    width = int(win_s * fs)
    if width < 1:
        raise ValueError("win_s * fs must describe at least one sample per window")
    length = (len(acc_g) // width) * width
    if length == 0:
        return np.empty((0, 3), dtype=np.float64)
    blocks = acc_g[:length].reshape(-1, width, 3)
    blocks = blocks[np.isfinite(blocks).all(axis=(1, 2))]
    if len(blocks) == 0:
        return np.empty((0, 3), dtype=np.float64)
    keep = (blocks.std(axis=1) < sd_thresh).all(axis=1)
    return blocks[keep].mean(axis=1)


def infer_settings(raw, fs, bits=None, rng=None):
    """Infer bit depth and choose the range with still magnitude nearest 1 g."""
    fs = _positive_number(fs, "fs")
    raw = _xyz_array(raw, "raw")
    if bits is not None:
        bits = _bit_depth(bits)
    if rng is not None:
        rng = _dynamic_range(rng)
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        if bits is not None and rng is not None:
            return bits, rng, []
        raise ValueError("Cannot infer activPAL settings from acceleration containing only NaN values")
    if bits is None:
        bits = 10 if finite.max() > 255 else 8
    _validate_raw(raw, bits)
    results = []
    for candidate in (rng,) if rng is not None else CANDIDATE_RANGES:
        acceleration = counts_to_g(raw, bits, candidate)
        step = 2 * candidate / 2 ** bits
        means = still_windows(acceleration, fs, sd_thresh=max(0.013, 1.5 * step))
        magnitude = float(np.median(np.linalg.norm(means, axis=1))) if len(means) else np.nan
        results.append((candidate, magnitude, len(means)))
    valid = [trial for trial in results if np.isfinite(trial[1])]
    if not valid:
        return bits, rng or 2, results
    # Zero magnitude has infinite log-distance and cannot be evidence of gravity.
    best = min(valid, key=lambda trial: abs(np.log(trial[1])) if trial[1] > 0 else np.inf)
    return bits, best[0], results
