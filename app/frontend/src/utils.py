import shutil
import tempfile
import hashlib
import json
from pathlib import Path
from backend.atomic_io import atomic_path


def stage_uploaded_files(file_list, run_dir=None):
    """
    Gradio uploads directories as lists of files. This moves them 
    into a structured temporary folder for the backend to process.
    """
    run_dir = str(run_dir) if run_dir else tempfile.mkdtemp(prefix="actipass_run_")
    input_dir = Path(run_dir) / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    staged_paths = []
    records = []
    used = {p.name.casefold() for p in input_dir.iterdir()}
    reserved = {Path(p).name.casefold() for p in file_list}
    name_counts = {}
    for src_path in file_list:
        source = Path(src_path)
        original_name = source.name
        count = name_counts.get(original_name.lower(), 0) + 1
        name_counts[original_name.lower()] = count
        if count == 1:
            staged_name = original_name
        else:
            if original_name.lower().endswith(".csv.gz"):
                stem, suffix = original_name[:-7], ".csv.gz"
            else:
                stem, suffix = source.stem, source.suffix
            staged_name = f"{stem}__{count}{suffix}"
        while staged_name.casefold() in used or (count > 1 and staged_name.casefold() in reserved):
            count += 1
            if original_name.lower().endswith('.csv.gz'):
                stem, suffix = original_name[:-7], '.csv.gz'
            else:
                stem, suffix = source.stem, source.suffix
            staged_name = f'{stem}__{count}{suffix}'
        used.add(staged_name.casefold())
        dst_path = input_dir / staged_name
        shutil.copy2(src_path, dst_path)
        staged_paths.append(str(dst_path))
        with dst_path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        records.append(dict(name=staged_name, size=dst_path.stat().st_size, sha256=digest))

    marker = input_dir / '.passomni-staged-inputs.json'
    if marker.exists():
        raise ValueError('This upload staging directory already has an ownership record')
    with atomic_path(marker) as temporary:
        temporary.write_text(json.dumps(dict(format='passomni-upload-staging-v1', files=records), indent=2))

    return run_dir, str(input_dir), staged_paths


def cleanup_staged_files(run_dir):
    if run_dir:
        shutil.rmtree(run_dir, ignore_errors=True)
