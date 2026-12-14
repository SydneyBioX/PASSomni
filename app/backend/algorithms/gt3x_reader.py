"""Byte-buffered ActiPy 3.8 GT3X decode, with unchanged QC/nonwear behavior.

Copyright © 2022, University of Oxford. The bundled Java decoder derives from
ActiPy 3.8.0; see gt3x_java/LICENSE.md and gt3x_java/README.md.
"""
from functools import lru_cache
import hashlib
import logging
from pathlib import Path
import subprocess
import tempfile

import actipy
from actipy import reader
import numpy as np
import pandas as pd

_UPSTREAM_HASHES = {
    'ActigraphReader.java': 'b42c0ab6f87365e72d0b002b40b05780a0dc475131be78e07731f38d0d156c2c',
    'NpyWriter.java': 'c8be6387b31368a689407815d7573d2379ea0420348e9a766f1c44f647ce3422',
}


@lru_cache(maxsize=4)
def _compatible(java_root):
    """Use the verified decoder only for the precise tested upstream contract."""
    if getattr(actipy, '__version__', '') != '3.8.0':
        return False
    upstream_root = Path(actipy.__file__).resolve().parent
    for name, expected in _UPSTREAM_HASHES.items():
        source = upstream_root / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            return False
        if not (Path(java_root) / name.replace('.java', '.class')).is_file():
            return False
    return True


def read_gt3x(path, java_root, detect_nonwear=True, flag_nonwear_kwargs=None):
    """Match read_device(lowpass=None, calibrate=False, resample=None).

    Unsupported ActiPy versions retain the upstream decoder. No global ActiPy
    functions are patched, so another reader can safely operate concurrently.
    The private NumPy exchange file is required by the Java reader and is
    removed when decoding succeeds or fails.
    """
    path, java_root = Path(path), Path(java_root)
    if not _compatible(str(java_root.resolve())):
        logging.getLogger(__name__).info('Using original ActiPy GT3X reader: unverified upstream version or missing bundled decoder')
        return actipy.read_device(
            str(path), lowpass_hz=None, calibrate_gravity=False,
            detect_nonwear=detect_nonwear, resample_hz=None,
            flag_nonwear_kwargs=flag_nonwear_kwargs, verbose=False,
        )
    with tempfile.TemporaryDirectory(prefix='passomni-gt3x-') as temporary:
        command = ['java', '-XX:ParallelGCThreads=1', '-cp', str(java_root),
                   'ActigraphReader', '-i', str(path), '-o', temporary]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode:
            detail = (completed.stderr or completed.stdout).strip()
            raise ValueError(f'GT3X decoder failed for {path} (exit {completed.returncode}): {detail or "no decoder diagnostic"}')
        info = {'Filename': str(path), 'Filesize(MB)': round(path.stat().st_size / (1024 * 1024), 1)}
        info.update(reader.get_device_info(str(path)))
        with (Path(temporary) / 'info.txt').open() as handle:
            info.update(line.rstrip('\n').split(':', 1) for line in handle if line.strip())
        for field in ('ReadOK', 'ReadErrors'):
            info[field] = int(info[field])
        info['SampleRate'] = float(info['SampleRate'])
        data_mmap = np.load(Path(temporary) / 'data.npy', mmap_mode='r')
        data = pd.DataFrame({column: np.asarray(data_mmap[column]) for column in data_mmap.dtype.names}, copy=True)
        data.set_index('time', inplace=True)
        del data_mmap
    data, qc_info = reader.P.quality_control(data, info['SampleRate'])
    qc_info['ReadErrors'] += info['ReadErrors']
    info.update(qc_info)
    if len(data) and detect_nonwear:
        data, nonwear_info = reader.P.flag_nonwear(data, **(flag_nonwear_kwargs or {}))
        info.update(nonwear_info)
    return data, info
