"""
Unified pipeline for .cwa / .gt3x wearable files.

Two modes
---------
1) Single folder:
   - Process all .cwa and .gt3x files with actipy.
   - Save one .npz per raw file.

2) Two folders:
   - Process all .cwa and .gt3x files in both folders with actipy.
   - Pair processed files by subject_id and time overlap.
   - Align paired files by timestamps.
   - Save one merged .npz per valid pair.

Optional:
   - Split merged .npz files into sliding windows.

Output format
-------------
Single-device processed file:
    time: datetime64[ns]
    x, y, z: float32
    data: shape (n, 3), float32
    source_file
    info_json

Merged two-device file:
    time: numeric seconds
    data: shape (n, 3, 2), float32
          data[:, :, 0] = device_a
          data[:, :, 1] = device_b
    device_order
    axis_order
"""

from __future__ import annotations

import argparse
import json
import os
import re
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from actipy import read_device


# ============================================================
# Basic utilities
# ============================================================

def find_raw_files(data_dir: Path) -> List[Path]:
    """Find .cwa and .gt3x files in one folder."""
    return sorted(list(data_dir.glob("*.cwa")) + list(data_dir.glob("*.gt3x")))


def parse_subject_id(path_or_name) -> Optional[str]:
    """
    Extract subject id from filename.

    Default rule:
    - use leading digits, e.g. 123_xxx.cwa -> 123
    - if no leading digits, use the stem before the first underscore

    Modify this function if your filename rule is different.
    """
    name = Path(path_or_name).name
    m = re.match(r"^(\d+)", name)
    if m:
        return m.group(1)

    stem = Path(name).stem
    if "_" in stem:
        return stem.split("_")[0]

    return stem if stem else None


def to_seconds(time_arr) -> np.ndarray:
    """Convert numeric/datetime/string time array to float seconds."""
    t = np.asarray(time_arr)

    if np.issubdtype(t.dtype, np.number):
        return t.astype(np.float64)

    if np.issubdtype(t.dtype, np.datetime64):
        return t.astype("datetime64[ns]").astype(np.int64) / 1e9

    t_dt = np.asarray(t, dtype="datetime64[ns]")
    return t_dt.astype(np.int64) / 1e9


def safe_json(obj) -> np.ndarray:
    """Convert metadata to a JSON string stored as scalar numpy array."""
    try:
        return np.array(json.dumps(obj, ensure_ascii=False, default=str))
    except Exception:
        return np.array(json.dumps({"repr": repr(obj)}, ensure_ascii=False))


def save_npz(out_path: Path, compressed: bool = True, **payload):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(out_path, **payload)
    else:
        np.savez(out_path, **payload)


# ============================================================
# 1. Actipy processing
# ============================================================

def process_raw_file(
    file_path: Path,
    out_dir: Path,
    lowpass_hz: float = 20,
    calibrate_gravity: bool = True,
    detect_nonwear: bool = True,
    resample_hz: int = 50,
    overwrite: bool = False,
    compressed: bool = True,
) -> Dict:
    """
    Process one .cwa/.gt3x file with actipy and save as .npz.

    Saved keys:
    - time
    - x, y, z
    - data, shape (n, 3)
    - source_file
    - subject_id
    - info_json
    """
    out_path = out_dir / f"{file_path.stem}.npz"

    if out_path.exists() and not overwrite:
        return {
            "status": "skipped",
            "input": str(file_path),
            "output": str(out_path),
            "error": None,
        }

    try:
        data_df, info = read_device(
            str(file_path),
            lowpass_hz=lowpass_hz,
            calibrate_gravity=calibrate_gravity,
            detect_nonwear=detect_nonwear,
            resample_hz=resample_hz,
        )

        if not isinstance(data_df.index, pd.DatetimeIndex):
            data_df.index = pd.to_datetime(data_df.index)

        required = ["x", "y", "z"]
        missing = [c for c in required if c not in data_df.columns]
        if missing:
            raise ValueError(f"Missing columns {missing} in {file_path}")

        time = data_df.index.to_numpy(dtype="datetime64[ns]")
        xyz = data_df[required].to_numpy(dtype=np.float32, copy=True)

        save_npz(
            out_path,
            compressed=compressed,
            time=time,
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            data=xyz,
            subject_id=np.array(str(parse_subject_id(file_path))),
            source_file=np.array(str(file_path)),
            info_json=safe_json(info),
            axis_order=np.array(["x", "y", "z"], dtype=object),
            resample_hz=np.array(resample_hz),
        )

        return {
            "status": "success",
            "input": str(file_path),
            "output": str(out_path),
            "error": None,
        }

    except Exception as e:
        return {
            "status": "failed",
            "input": str(file_path),
            "output": None,
            "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        }


def process_folder(
    data_dir: Path,
    out_dir: Path,
    workers: int = 4,
    overwrite: bool = False,
    lowpass_hz: float = 20,
    calibrate_gravity: bool = True,
    detect_nonwear: bool = True,
    resample_hz: int = 50,
    compressed: bool = True,
) -> List[Dict]:
    """Process all .cwa/.gt3x files in one folder."""
    files = find_raw_files(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[process] {data_dir}")
    print(f"[process] found raw files: {len(files)}")
    print(f"[process] output: {out_dir}")

    if not files:
        return []

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                process_raw_file,
                f,
                out_dir,
                lowpass_hz,
                calibrate_gravity,
                detect_nonwear,
                resample_hz,
                overwrite,
                compressed,
            )
            for f in files
        ]

        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            print(f"[process {i}/{len(futures)}] {r['status']}: {Path(r['input']).name}")

    pd.DataFrame(results).to_csv(out_dir / "processing_log.csv", index=False)
    return results


# ============================================================
# 2. Load processed files
# ============================================================

def load_processed_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load one single-device processed npz.

    Returns
    -------
    xyz:
        shape (n, 3)
    time_seconds:
        shape (n,)
    meta:
        metadata dict
    """
    with np.load(npz_path, allow_pickle=True) as z:
        if "data" in z:
            xyz = np.asarray(z["data"], dtype=np.float32)
        else:
            xyz = np.stack(
                [
                    np.asarray(z["x"], dtype=np.float32),
                    np.asarray(z["y"], dtype=np.float32),
                    np.asarray(z["z"], dtype=np.float32),
                ],
                axis=1,
            )

        time_seconds = to_seconds(z["time"])

        meta = {
            "subject_id": str(z["subject_id"].item()) if "subject_id" in z and z["subject_id"].shape == () else parse_subject_id(npz_path),
            "source_file": z["source_file"] if "source_file" in z else np.array(str(npz_path)),
            "info_json": z["info_json"] if "info_json" in z else np.array("{}"),
        }

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected xyz shape (n, 3), got {xyz.shape}: {npz_path}")

    if len(xyz) != len(time_seconds):
        raise ValueError(f"Length mismatch: data={len(xyz)}, time={len(time_seconds)} in {npz_path}")

    if len(time_seconds) == 0:
        raise ValueError(f"Empty time array in {npz_path}")

    if not np.all(np.diff(time_seconds) >= 0):
        raise ValueError(f"Time is not sorted: {npz_path}")

    return xyz, time_seconds, meta


def scan_processed_file(npz_path: Path, device_name: str) -> Dict:
    """Load only time range and metadata for pairing."""
    with np.load(npz_path, allow_pickle=True) as z:
        t = to_seconds(z["time"])
        sid = str(z["subject_id"].item()) if "subject_id" in z and z["subject_id"].shape == () else parse_subject_id(npz_path)

    if len(t) == 0:
        raise ValueError(f"Empty time array: {npz_path}")

    return {
        "path": str(npz_path),
        "filename": npz_path.name,
        "stem": npz_path.stem,
        "device": device_name,
        "subject_id": sid,
        "start": float(t[0]),
        "end": float(t[-1]),
        "n": int(len(t)),
    }


# ============================================================
# 3. Pairing and merging
# ============================================================

def overlap_seconds(a: Dict, b: Dict) -> float:
    """Return time overlap in seconds."""
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def pair_by_subject_and_overlap(
    records_a: List[Dict],
    records_b: List[Dict],
    min_overlap_seconds: float = 600,
) -> List[Dict]:
    """
    Greedy one-to-one pairing.

    Pair condition:
    - same subject_id
    - time overlap >= min_overlap_seconds

    If multiple possible pairs exist, keep the largest-overlap pairs first.
    """
    a_by_sid = defaultdict(list)
    b_by_sid = defaultdict(list)

    for r in records_a:
        a_by_sid[r["subject_id"]].append(r)
    for r in records_b:
        b_by_sid[r["subject_id"]].append(r)

    pairs = []
    for sid in sorted(set(a_by_sid) & set(b_by_sid)):
        candidates = []
        for i, a in enumerate(a_by_sid[sid]):
            for j, b in enumerate(b_by_sid[sid]):
                ov = overlap_seconds(a, b)
                if ov >= min_overlap_seconds:
                    candidates.append((ov, i, j, a, b))

        candidates.sort(reverse=True, key=lambda x: x[0])

        used_a = set()
        used_b = set()
        for ov, i, j, a, b in candidates:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            pairs.append({"subject_id": sid, "a": a, "b": b, "overlap_seconds": ov})

    return pairs


def align_two_devices(
    xyz_a: np.ndarray,
    time_a: np.ndarray,
    xyz_b: np.ndarray,
    time_b: np.ndarray,
    tolerance_seconds: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align two sorted time series by two-pointer matching.

    No interpolation is used.
    One sample can be used at most once.
    """
    i, j = 0, 0
    keep_a, keep_b, keep_t = [], [], []

    while i < len(time_a) and j < len(time_b):
        diff = time_a[i] - time_b[j]

        if abs(diff) <= tolerance_seconds:
            keep_a.append(xyz_a[i])
            keep_b.append(xyz_b[j])
            keep_t.append(max(time_a[i], time_b[j]))
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1

    if len(keep_t) == 0:
        raise ValueError(f"No matched samples within {tolerance_seconds} seconds")

    return (
        np.asarray(keep_a, dtype=np.float32),
        np.asarray(keep_b, dtype=np.float32),
        np.asarray(keep_t, dtype=np.float64),
    )


def merge_pair(
    pair: Dict,
    out_dir: Path,
    device_a_name: str = "device_a",
    device_b_name: str = "device_b",
    tolerance_seconds: float = 0.1,
    overwrite: bool = False,
    compressed: bool = True,
) -> Dict:
    """Merge one paired file into shape (n, 3, 2)."""
    a = pair["a"]
    b = pair["b"]

    out_name = f"{pair['subject_id']}_{a['stem']}__{b['stem']}_merged.npz"
    out_path = out_dir / out_name

    if out_path.exists() and not overwrite:
        return {
            "status": "skipped",
            "subject_id": pair["subject_id"],
            "output": str(out_path),
            "error": None,
        }

    try:
        xyz_a, t_a, meta_a = load_processed_npz(Path(a["path"]))
        xyz_b, t_b, meta_b = load_processed_npz(Path(b["path"]))

        a_aligned, b_aligned, t = align_two_devices(
            xyz_a,
            t_a,
            xyz_b,
            t_b,
            tolerance_seconds=tolerance_seconds,
        )

        data = np.stack([a_aligned, b_aligned], axis=-1).astype(np.float32)

        save_npz(
            out_path,
            compressed=compressed,
            data=data,
            time=t,
            subject_id=np.array(pair["subject_id"]),
            device_order=np.array([device_a_name, device_b_name], dtype=object),
            axis_order=np.array(["x", "y", "z"], dtype=object),
            file_a=np.array(a["filename"]),
            file_b=np.array(b["filename"]),
            source_file_a=meta_a["source_file"],
            source_file_b=meta_b["source_file"],
            info_json_a=meta_a["info_json"],
            info_json_b=meta_b["info_json"],
            overlap_seconds=np.array(pair["overlap_seconds"]),
            tolerance_seconds=np.array(tolerance_seconds),
            matched_samples=np.array(len(t)),
            align_method=np.array("two_pointer_no_interpolation"),
        )

        return {
            "status": "success",
            "subject_id": pair["subject_id"],
            "file_a": a["filename"],
            "file_b": b["filename"],
            "matched_samples": len(t),
            "overlap_seconds": pair["overlap_seconds"],
            "output": str(out_path),
            "error": None,
        }

    except Exception as e:
        return {
            "status": "failed",
            "subject_id": pair["subject_id"],
            "file_a": a["filename"],
            "file_b": b["filename"],
            "output": None,
            "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        }


def merge_processed_folders(
    processed_dir_a: Path,
    processed_dir_b: Path,
    out_dir: Path,
    device_a_name: str = "device_a",
    device_b_name: str = "device_b",
    min_overlap_seconds: float = 600,
    tolerance_seconds: float = 0.1,
    workers: int = 4,
    overwrite: bool = False,
    compressed: bool = True,
) -> List[Dict]:
    """Pair and merge all processed npz files from two folders."""
    out_dir.mkdir(parents=True, exist_ok=True)

    files_a = sorted(processed_dir_a.glob("*.npz"))
    files_b = sorted(processed_dir_b.glob("*.npz"))

    files_a = [p for p in files_a if not p.name.endswith("_merged.npz")]
    files_b = [p for p in files_b if not p.name.endswith("_merged.npz")]

    print(f"[merge] {device_a_name}: {len(files_a)} processed files")
    print(f"[merge] {device_b_name}: {len(files_b)} processed files")

    records_a = [scan_processed_file(p, device_a_name) for p in files_a]
    records_b = [scan_processed_file(p, device_b_name) for p in files_b]

    pairs = pair_by_subject_and_overlap(
        records_a,
        records_b,
        min_overlap_seconds=min_overlap_seconds,
    )

    print(f"[merge] valid pairs: {len(pairs)}")

    if not pairs:
        return []

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                merge_pair,
                pair,
                out_dir,
                device_a_name,
                device_b_name,
                tolerance_seconds,
                overwrite,
                compressed,
            )
            for pair in pairs
        ]

        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            print(f"[merge {i}/{len(futures)}] {r['status']}: subject={r['subject_id']}")

    pd.DataFrame(results).to_csv(out_dir / "merge_log.csv", index=False)
    return results


# ============================================================
# 4. Optional window split
# ============================================================

def continuous_segments(time_seconds: np.ndarray, gap_tolerance_seconds: float = 0.04) -> List[Tuple[int, int]]:
    """Split sequence into continuous parts based on timestamp gaps."""
    if len(time_seconds) == 0:
        return []

    breaks = np.where(np.diff(time_seconds) > gap_tolerance_seconds)[0]
    starts = [0] + [int(x + 1) for x in breaks]
    ends = [int(x + 1) for x in breaks] + [len(time_seconds)]
    return list(zip(starts, ends))


def iter_windows(start: int, end: int, window_size: int, stride: int) -> Iterable[Tuple[int, int]]:
    """Yield sliding window index pairs [start, end)."""
    if end - start < window_size:
        return
    for s in range(start, end - window_size + 1, stride):
        yield s, s + window_size


def split_merged_file_to_windows(
    merged_npz: Path,
    out_dir: Path,
    window_size: int = 15000,
    stride: int = 7500,
    gap_tolerance_seconds: float = 0.04,
    overwrite: bool = False,
    compressed: bool = True,
) -> Dict:
    """Split one merged npz file into window npz files."""
    try:
        with np.load(merged_npz, allow_pickle=True) as z:
            data = np.asarray(z["data"], dtype=np.float32)
            time = to_seconds(z["time"])
            subject_id = str(z["subject_id"].item()) if "subject_id" in z and z["subject_id"].shape == () else parse_subject_id(merged_npz)
            device_order = z["device_order"] if "device_order" in z else np.array(["device_a", "device_b"], dtype=object)

        if data.ndim != 3 or data.shape[1] != 3 or data.shape[2] != 2:
            raise ValueError(f"Expected merged data shape (n, 3, 2), got {data.shape}")

        subject_out = out_dir / subject_id
        subject_out.mkdir(parents=True, exist_ok=True)

        n_windows = 0
        for seg_idx, (seg_start, seg_end) in enumerate(continuous_segments(time, gap_tolerance_seconds)):
            for win_idx, (s, e) in enumerate(iter_windows(seg_start, seg_end, window_size, stride)):
                out_name = f"{subject_id}_{merged_npz.stem}_seg{seg_idx:03d}_win{win_idx:05d}.npz"
                out_path = subject_out / out_name

                if out_path.exists() and not overwrite:
                    continue

                save_npz(
                    out_path,
                    compressed=compressed,
                    data=data[s:e],
                    time=time[s:e],
                    subject_id=np.array(subject_id),
                    source_merged_file=np.array(merged_npz.name),
                    global_start_idx=np.array(s),
                    global_end_idx=np.array(e),
                    segment_index=np.array(seg_idx),
                    window_index=np.array(win_idx),
                    window_size=np.array(window_size),
                    stride=np.array(stride),
                    device_order=device_order,
                    axis_order=np.array(["x", "y", "z"], dtype=object),
                )
                n_windows += 1

        return {
            "status": "success",
            "file": merged_npz.name,
            "subject_id": subject_id,
            "n_windows": n_windows,
            "error": None,
        }

    except Exception as e:
        return {
            "status": "failed",
            "file": merged_npz.name,
            "subject_id": None,
            "n_windows": 0,
            "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        }


def split_merged_folder_to_windows(
    merged_dir: Path,
    out_dir: Path,
    window_size: int = 15000,
    stride: int = 7500,
    gap_tolerance_seconds: float = 0.04,
    workers: int = 4,
    overwrite: bool = False,
    compressed: bool = True,
) -> List[Dict]:
    """Split all merged npz files in a folder."""
    merged_files = sorted(merged_dir.glob("*_merged.npz"))
    print(f"[window] merged files: {len(merged_files)}")

    if not merged_files:
        return []

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                split_merged_file_to_windows,
                p,
                out_dir,
                window_size,
                stride,
                gap_tolerance_seconds,
                overwrite,
                compressed,
            )
            for p in merged_files
        ]

        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            print(f"[window {i}/{len(futures)}] {r['status']}: {r['file']} windows={r['n_windows']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_dir / "window_log.csv", index=False)
    return results


# ============================================================
# 5. Main CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Process .cwa/.gt3x files with actipy, optionally pair and merge two folders."
    )

    parser.add_argument("--dir_a", type=str, required=True, help="First raw data folder")
    parser.add_argument("--dir_b", type=str, default=None, help="Second raw data folder. If provided, files are paired and merged.")

    parser.add_argument("--out_dir", type=str, required=True, help="Main output folder")

    parser.add_argument("--name_a", type=str, default="device_a", help="Name of first device, e.g. wrist")
    parser.add_argument("--name_b", type=str, default="device_b", help="Name of second device, e.g. thigh")

    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--lowpass_hz", type=float, default=20)
    parser.add_argument("--resample_hz", type=int, default=50)
    parser.add_argument("--calibrate_gravity", action="store_true", default=True)
    parser.add_argument("--no_calibrate_gravity", action="store_false", dest="calibrate_gravity")
    parser.add_argument("--detect_nonwear", action="store_true", default=True)
    parser.add_argument("--no_detect_nonwear", action="store_false", dest="detect_nonwear")

    parser.add_argument("--min_overlap_seconds", type=float, default=600.0)
    parser.add_argument("--tolerance_seconds", type=float, default=0.1)

    parser.add_argument("--make_windows", action="store_true")
    parser.add_argument("--window_size", type=int, default=15000)
    parser.add_argument("--stride", type=int, default=7500)
    parser.add_argument("--gap_tolerance_seconds", type=float, default=0.04)

    parser.add_argument("--no_compress", action="store_true")

    args = parser.parse_args()

    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b) if args.dir_b else None
    out_root = Path(args.out_dir)
    compressed = not args.no_compress

    processed_a = out_root / f"processed_{args.name_a}"
    process_folder(
        data_dir=dir_a,
        out_dir=processed_a,
        workers=args.workers,
        overwrite=args.overwrite,
        lowpass_hz=args.lowpass_hz,
        calibrate_gravity=args.calibrate_gravity,
        detect_nonwear=args.detect_nonwear,
        resample_hz=args.resample_hz,
        compressed=compressed,
    )

    # Mode 1: only process one folder
    if dir_b is None:
        print("\nDone: single-folder processing only.")
        print(f"Processed files saved to: {processed_a}")
        return

    # Mode 2: process two folders and merge
    processed_b = out_root / f"processed_{args.name_b}"
    process_folder(
        data_dir=dir_b,
        out_dir=processed_b,
        workers=args.workers,
        overwrite=args.overwrite,
        lowpass_hz=args.lowpass_hz,
        calibrate_gravity=args.calibrate_gravity,
        detect_nonwear=args.detect_nonwear,
        resample_hz=args.resample_hz,
        compressed=compressed,
    )

    merged_dir = out_root / "merged"
    merge_processed_folders(
        processed_dir_a=processed_a,
        processed_dir_b=processed_b,
        out_dir=merged_dir,
        device_a_name=args.name_a,
        device_b_name=args.name_b,
        min_overlap_seconds=args.min_overlap_seconds,
        tolerance_seconds=args.tolerance_seconds,
        workers=args.workers,
        overwrite=args.overwrite,
        compressed=compressed,
    )

    if args.make_windows:
        window_dir = out_root / "windows"
        split_merged_folder_to_windows(
            merged_dir=merged_dir,
            out_dir=window_dir,
            window_size=args.window_size,
            stride=args.stride,
            gap_tolerance_seconds=args.gap_tolerance_seconds,
            workers=args.workers,
            overwrite=args.overwrite,
            compressed=compressed,
        )

    print("\nDone.")
    print(f"Processed A: {processed_a}")
    print(f"Processed B: {processed_b}")
    print(f"Merged:      {merged_dir}")
    if args.make_windows:
        print(f"Windows:     {out_root / 'windows'}")


if __name__ == "__main__":
    main()