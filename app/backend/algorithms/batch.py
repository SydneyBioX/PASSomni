"""Persistent participant-boundary orchestration; scientific functions stay upstream."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
import time
import threading
import traceback
import shutil
import logging
import gc

import pandas as pd
from backend.atomic_io import atomic_path, AtomicCommitError

COLUMNS = ['source_file', 'sensor', 'status', 'middle_file', 'output_file',
           'valid_windows', 'started_at', 'finished_at', 'elapsed_sec', 'error',
           'failed_stage', 'exception_type', 'error_log', 'attempt_count']


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(value, path):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')


@contextmanager
def run_lock(directory):
    """OS lock releases on crashes, including interrupted Python sessions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('This run is already active') from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('This run is already active') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def load_manifest(directory):
    path = Path(directory) / 'manifest.csv'
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    # Explicit close matters on Windows: replacement must never race a retained
    # pandas reader belonging to this application.
    with path.open(newline='', encoding='utf-8') as handle:
        frame = pd.read_csv(handle, keep_default_na=False)
    for column in COLUMNS:
        if column not in frame:
            frame[column] = 0 if column == 'attempt_count' else ''
    return frame


def progress(directory):
    frame = load_manifest(directory)
    counts = frame.status.value_counts().to_dict()
    completed = counts.get('success', 0) + counts.get('failed', 0)
    running = frame.loc[frame.status.eq('running'), 'source_file'].tolist()
    remaining = len(frame) - completed
    durations = pd.to_numeric(frame.loc[frame.status.isin(['success', 'failed']), 'elapsed_sec'], errors='coerce').dropna()
    metadata_path = Path(directory) / 'run.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    timing = metadata.get('execution', {})
    try:
        calendar = max(0., (datetime.now(timezone.utc) - datetime.fromisoformat(metadata['created_at'])).total_seconds())
    except (KeyError, ValueError):
        calendar = 0.
    failures = frame.loc[frame.status.eq('failed'), ['source_file', 'failed_stage', 'error', 'error_log']].to_dict('records')
    return dict(run_dir=str(directory), run_id=Path(directory).name, total=len(frame),
                completed=completed, counts=counts, current_file=running[0] if running else None,
                percent=100 * completed / len(frame) if len(frame) else 0,
                eta_sec=float(durations.mean() * remaining) if len(durations) else None,
                stage=timing.get('stage', 'Waiting'), heartbeat_at=timing.get('heartbeat_at'),
                execution_elapsed_sec=timing.get('elapsed_sec', 0.),
                cumulative_processing_sec=metadata.get('cumulative_processing_sec', 0.),
                calendar_elapsed_sec=calendar, failures=failures,
                diagnostics_dir=metadata.get('diagnostics_dir', ''))


class ExecutionClock:
    """Persist execution time without counting downtime as processing time."""
    def __init__(self, directory, metadata):
        self.directory, self.metadata = Path(directory), metadata
        self.started = time.monotonic()
        self.base = float(metadata.get('cumulative_processing_sec', 0.))
        self.lock = threading.RLock()
        self.finished = threading.Event()
        self.error = None
        metadata['execution'] = dict(started_at=utcnow(), stage='Preparing', active=True)
        self.update('Preparing')
        self.thread = threading.Thread(target=self._heartbeat, daemon=True, name='passomni-heartbeat')
        self.thread.start()

    def _heartbeat(self):
        while not self.finished.wait(5):
            try:
                self.update()
            except Exception as error:
                self.error = error
                return

    def update(self, stage=None, source=None):
        with self.lock:
            if self.error is not None:
                raise self.error
            elapsed = time.monotonic() - self.started
            state = self.metadata['execution']
            state.update(elapsed_sec=elapsed, heartbeat_at=utcnow())
            if stage is not None:
                state['stage'] = stage
            if source is not None:
                state['source_file'] = str(source)
            self.metadata['cumulative_processing_sec'] = self.base + elapsed
            atomic_json(self.metadata, self.directory / 'run.json')

    def close(self, stage):
        self.finished.set()
        self.thread.join()
        self.metadata['execution']['active'] = False
        self.update(stage)


def _diagnostics_directory(run_dir):
    root = Path(os.getenv('PASSOMNI_DEBUG_DIR', str(Path(__file__).resolve().parents[3] / 'debug')))
    key = hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]
    destination = root / 'logs' / 'runs' / (run_dir.name + '-' + key)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _remove_stale_work(run_dir):
    """Only our marked scratch tree, while holding this run's OS lock."""
    work = run_dir / '.work'
    marker = work / '.passomni-scratch'
    if work.exists():
        if work.is_symlink() or not marker.is_file() or marker.read_text() != 'PASSomni temporary participant data v1\n':
            raise ValueError(f'Unrecognized scratch directory; inspect without deleting: {work}')
        shutil.rmtree(work)


@contextmanager
def participant_workspace(run_dir):
    work = run_dir / '.work'
    try:
        work.mkdir(exist_ok=True)
        (work / '.passomni-scratch').write_text('PASSomni temporary participant data v1\n')
        temporary = tempfile.TemporaryDirectory(prefix='participant-', dir=work)
    except OSError as error:
        raise RunStorageError(f'Cannot create participant temporary storage: {work}: {error}') from error
    try:
        yield Path(temporary.name)
    finally:
        try:
            temporary.cleanup()
            # Parent is exclusively ours under run_lock; never clean an input tree.
            _remove_stale_work(run_dir)
        except (OSError, ValueError) as error:
            raise RunStorageError(f'Cannot clean participant temporary storage: {work}: {error}') from error


class RunStorageError(RuntimeError):
    """Temporary/state storage failure requires stopping the entire run."""


def release_staged_upload(source, run_dir, logger):
    """Release only byte-verified application copies after durable success."""
    inputs = run_dir / 'inputs'
    marker = inputs / '.passomni-staged-inputs.json'
    if source.parent != inputs.resolve() or not marker.is_file() or source.is_symlink():
        return
    ownership = json.loads(marker.read_text())
    if ownership.get('format') != 'passomni-upload-staging-v1':
        return
    record = next((r for r in ownership.get('files', []) if r.get('name') == source.name), None)
    if record is None or not source.is_file():
        return
    if source.stat().st_size != record.get('size'):
        logger.warning('Retained changed upload staging file %s', source)
        return
    with source.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if digest != record.get('sha256'):
        logger.warning('Retained changed upload staging file %s', source)
        return
    source.unlink()
    logger.info('Released committed upload copy %s; original user input was not touched', source)


def _combine(paths, destination, columns):
    """Stream checkpoints from participant artifacts instead of retaining signals."""
    with atomic_path(destination) as temporary:
        with temporary.open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output)
            writer.writerow(columns)
            for path in paths:
                with Path(path).open(newline='', encoding='utf-8') as source:
                    reader = csv.reader(source)
                    header = next(reader)
                    if header != list(columns):
                        raise ValueError(f'Unexpected output columns in {path}')
                    writer.writerows(reader)


def run_batch(context, sensor, run_dir, retry_failed=True, stop_event=None):
    from backend.algorithms import dashboard_pipeline as pipeline
    from backend.algorithms import sensor_extensions as extensions

    run_dir = Path(run_dir).expanduser().resolve()
    input_dir = str(Path(context.data_dir).expanduser().resolve())
    if run_dir.is_relative_to(Path(input_dir)):
        # Validate before run_lock creates directories or a lock in raw inputs.
        raise ValueError('Run directory must be outside the recursively scanned input directory')
    with run_lock(run_dir):
        inference = pipeline._load_dashboard_inference()
        config = inference.load_config(pipeline.CONFIG_PATH)
        config['window_seconds'] = pipeline.WINDOW_SECONDS
        device = inference.resolve_device(context.config.device or 'cuda:0')
        fingerprint = hashlib.sha256(pipeline.CONFIG_PATH.read_bytes()).hexdigest()
        metadata_path = run_dir / 'run.json'
        identity = dict(sensor=sensor, input_dir=input_dir, config_sha256=fingerprint,
                        input_sample_rate=context.config.sample_rate)
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if any(metadata.get(key) != value for key, value in identity.items()):
                raise ValueError('Resume requires the same input directory, sensor, sample rate and configuration')
        else:
            unexpected = [p.name for p in run_dir.iterdir() if p.name not in {'.run.lock', 'inputs'}]
            if unexpected:
                raise ValueError('Choose a new run directory or an existing PASSomni run with run.json')
            metadata = dict(identity, run_id=run_dir.name, created_at=utcnow())
            atomic_json(metadata, metadata_path)

        frame = load_manifest(run_dir)
        if not set(frame.status).issubset({'pending', 'running', 'success', 'failed'}):
            raise ValueError('Unsupported manifest status')
        if frame.source_file.duplicated().any():
            raise ValueError('Duplicate source_file in manifest; inspect the ledger before resuming')
        known = {os.path.normcase(str(Path(value).resolve())) for value in frame.source_file}
        additions = []
        try:
            discovered_files = inference.resolve_datafiles(input_dir)
        except FileNotFoundError:
            if frame.empty:
                raise
            discovered_files = []  # Completed upload copies may already be released.
        for discovered in discovered_files:
            source = Path(discovered).resolve()
            identity_key = os.path.normcase(str(source))
            if identity_key in known:
                continue
            known.add(identity_key)  # Includes earlier discoveries in this same scan.
            key = inference._source_cache_key(source)
            additions.append(dict(source_file=str(source), sensor=sensor, status='pending',
                middle_file='', output_file=str(run_dir / 'participants' / (key + '.csv')),
                valid_windows=0, started_at='', finished_at='', elapsed_sec='', error='',
                failed_stage='', exception_type='', error_log='', attempt_count=0))
        if additions:
            frame = pd.concat([frame, pd.DataFrame(additions)], ignore_index=True)
        eligible = frame.status.isin(['running', 'pending']) | (frame.status.eq('failed') & retry_failed)
        frame.loc[eligible, 'status'] = 'pending'
        frame = frame.astype(object)

        def save_manifest():
            with atomic_path(run_dir / 'manifest.csv') as temporary:
                frame[COLUMNS].to_csv(temporary, index=False)

        def checkpoint():
            paths = frame.loc[frame.status.eq('success'), 'output_file'].tolist()
            _combine(paths, run_dir / 'predictions.csv', pipeline.DETAILED_COLUMNS)
            _combine([str(Path(p).with_suffix('.summary.csv')) for p in paths],
                     run_dir / 'summary.csv', pipeline.SUMMARY_COLUMNS)

        for row in frame.loc[frame.status.eq('success')].itertuples():
            if not Path(row.output_file).is_file() or not Path(row.output_file).with_suffix('.summary.csv').is_file():
                raise ValueError(f'Successful participant output is missing: {row.source_file}')
        # Never erase unrecognized leftovers, old outputs or user files.
        _remove_stale_work(run_dir)
        diagnostics = _diagnostics_directory(run_dir)
        metadata['diagnostics_dir'] = str(diagnostics)
        save_manifest()
        checkpoint()
        log_handler = logging.FileHandler(diagnostics / 'events.log', encoding='utf-8')
        log_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger = logging.getLogger('passomni.batch.' + hashlib.sha256(str(run_dir).encode()).hexdigest()[:12])
        logger.setLevel(logging.INFO)
        logger.addHandler(log_handler)
        atomic_logger = logging.getLogger('backend.atomic_io')
        atomic_logger.addHandler(log_handler)
        bundles = {'base': None, 'sydney': None, 'intensity': None}
        outcome = 'Completed'
        clock = None
        try:
            clock = ExecutionClock(run_dir, metadata)
            for index in frame.index[frame.status.eq('pending')]:
                if stop_event is not None and stop_event.is_set():
                    outcome = 'Stopped after current participant'
                    break
                source = Path(frame.at[index, 'source_file'])
                frame.loc[index, ['status', 'started_at', 'finished_at', 'elapsed_sec', 'error', 'valid_windows',
                                  'failed_stage', 'exception_type', 'error_log']] = ['running', utcnow(), '', '', '', 0, '', '', '']
                frame.at[index, 'attempt_count'] = int(frame.at[index, 'attempt_count'] or 0) + 1
                save_manifest()
                started = time.monotonic()
                stage = 'preprocessing'
                completed_stages = []
                signal = processed = rows = info = summary = None
                try:
                    with participant_workspace(run_dir) as scratch:
                        clock.update(stage, source)
                        logger.info('START %s stage=%s', source, stage)
                        if not source.is_file():
                            raise FileNotFoundError(f'Input needed by unfinished participant is missing: {source}')
                        if source.suffix.lower() == '.datx':
                            signal, info = inference.preprocess_file(
                                source, context.config.sample_rate, config=config,
                                reader_info_callback=lambda read_info: record_reader_info(
                                    source, sensor, read_info, diagnostics, logger,
                                ),
                            )
                        else:
                            signal, info = inference.preprocess_file(source, context.config.sample_rate, config=config)
                        completed_stages.append(stage)
                        stage = 'activity_intensity'
                        clock.update(stage, source)
                        logger.info('STAGE %s %s', source, stage)
                        # Features are already consumed as an array; no retained cache.
                        rows = inference._predict_signal(signal, source, sensor, config, device, None, True, bundles)
                        completed_stages.append(stage)
                        processed = {str(source): {'signal': signal, 'info': info}}
                        stage = 'wrist_stepcount' if sensor == 'wrist' else 'thigh_cadence'
                        clock.update(stage, source)
                        logger.info('STAGE %s %s', source, stage)
                        if sensor == 'wrist':
                            rows, step_metadata = extensions.extend_wrist_source(source, rows, scratch / 'steps', device, processed, inference)
                        else:
                            rows = extensions.extend_thigh_source(str(source), rows, processed, scratch, inference, config)
                            step_metadata = {}
                        completed_stages.append(stage)
                        rows = pipeline._canonical_predictions(rows, sensor)
                        summary = pipeline._build_summary(rows, {str(source): step_metadata}, pipeline.WINDOW_SECONDS)
                        stage = 'committing_results'
                        clock.update(stage, source)
                        output_file = Path(frame.at[index, 'output_file'])
                        with atomic_path(output_file) as temporary:
                            rows.to_csv(temporary, index=False)
                        with atomic_path(output_file.with_suffix('.summary.csv')) as temporary:
                            summary.to_csv(temporary, index=False)
                        frame.at[index, 'valid_windows'] = len(rows)
                        frame.at[index, 'status'] = 'success'
                        # Commit ledger before scratch cleanup; successful results
                        # never depend on a temporary signal/cache/step artifact.
                        frame.at[index, 'finished_at'] = utcnow()
                        frame.at[index, 'elapsed_sec'] = round(time.monotonic() - started, 3)
                        save_manifest()
                        checkpoint()
                        logger.info('SUCCESS %s windows=%d elapsed=%.3fs', source, len(rows), time.monotonic()-started)
                except (AtomicCommitError, RunStorageError):
                    # State/result durability is a run-level failure, never a bad participant.
                    raise
                except OSError as error:
                    # Result/scratch I/O is systemic; decoding OSErrors are file-specific.
                    if stage == 'committing_results' or frame.at[index, 'status'] == 'success':
                        raise
                    record_failure(index, source, stage, completed_stages, error, started,
                                   frame, diagnostics, logger)
                    save_manifest()
                    checkpoint()
                except Exception as error:
                    if frame.at[index, 'status'] == 'success':
                        raise  # Never downgrade a durable participant commit.
                    record_failure(index, source, stage, completed_stages, error, started,
                                   frame, diagnostics, logger)
                    save_manifest()
                    checkpoint()
                finally:
                    signal = processed = rows = info = summary = None
                    gc.collect()
                clock.update('Participant completed', source)
                if frame.at[index, 'status'] == 'success':
                    # Cleanup failure is explicit and never downgrades an already
                    # committed success to a participant failure.
                    release_staged_upload(source, run_dir, logger)
        except BaseException:
            outcome = 'Run error; inspect diagnostics and resume ledger'
            logger.exception('SYSTEMIC RUN FAILURE')
            raise
        finally:
            try:
                if clock is not None:
                    clock.close(outcome)
            finally:
                atomic_logger.removeHandler(log_handler)
                logger.removeHandler(log_handler)
                log_handler.close()
        counts = frame.status.value_counts().to_dict()
        stopped = bool(stop_event is not None and stop_event.is_set())
        return dict(algorithm=sensor.title(), data=pd.read_csv(run_dir / 'summary.csv'),
                    run_dir=str(run_dir), run_id=run_dir.name, stopped=stopped,
                    success_count=counts.get('success', 0), partial_count=0,
                    failed_count=counts.get('failed', 0), pending_count=counts.get('pending', 0),
                    manifest_path=str(run_dir / 'manifest.csv'), summary_path=str(run_dir / 'summary.csv'),
                    results_path=str(run_dir / 'predictions.csv'), diagnostics_dir=str(diagnostics),
                    failures=progress(run_dir)['failures'],
                    detailed_paths=frame.loc[frame.status.eq('success'), 'output_file'].tolist())


def record_reader_info(source, sensor, info, diagnostics, logger):
    """Persist small DATX reader diagnostics before ActiPy/model processing."""
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    path = Path(diagnostics) / f'{key}-reader.json'
    atomic_json(dict(source_file=str(source), sensor=sensor, read=info), path)
    for message in info.get('warnings', []):
        logger.warning('DATX %s: %s', Path(source).name, message)


def record_failure(index, source, stage, completed_stages, error, started, frame, diagnostics, logger):
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    attempt = frame.at[index, 'attempt_count']
    log = diagnostics / f'{key}-attempt-{attempt}.log'
    with log.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(dict(source_file=str(source), sensor=frame.at[index, 'sensor'],
            failed_stage=stage, completed_stages=completed_stages, exception_type=type(error).__name__,
            message=str(error)), ensure_ascii=False, indent=2) + '\n')
        handle.write(''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    frame.loc[index, ['status', 'failed_stage', 'exception_type', 'error', 'error_log', 'finished_at', 'elapsed_sec']] = [
        'failed', stage, type(error).__name__, f'{type(error).__name__}: {error}'[:1000], str(log), utcnow(),
        round(time.monotonic()-started, 3)]
    logger.error('FAILED %s stage=%s log=%s: %s', source, stage, log, error)
