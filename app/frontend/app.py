import os
import queue
import signal
import sys
import threading
import time
import json
import uuid
from pathlib import Path

import gradio as gr
import gradio.http_server as gradio_http_server

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from frontend.src.utils import stage_uploaded_files
from frontend.src.layout import APP_CSS, APP_THEME, build_app_ui, build_progress_html
from frontend.src.api import trigger_inference, get_run_progress, request_stop, get_run_state, get_run_result
from frontend.src.components.kpi import build_dataset_summary_html, build_kpi_html
from frontend.src.components.charts import build_bar_chart_html
from frontend.src.components.gauges import build_gauge_html
import pandas as pd


DEFAULT_FRONTEND_PORT = 7860
FRONTEND_PORT_ATTEMPTS = 2000
PROGRESS_POLL_SECONDS = 1



def install_hard_interrupt_handler():
    def exit_now(signum, _frame):
        print(f"\nPASSomni frontend stopped by signal {signum}.", flush=True)
        os._exit(128 + signum)

    signal.signal(signal.SIGINT, exit_now)
    signal.signal(signal.SIGTERM, exit_now)


def start_inference_worker(input_dir, sensor_location, **options):
    results = queue.Queue(maxsize=1)

    def worker():
        try:
            result = trigger_inference(input_dir, sensor_location, **options)
        except Exception as error:
            result = {"status": "error", "error": str(error)}
        results.put(result)

    thread = threading.Thread(target=worker, name="passomni-inference-request", daemon=True)
    thread.start()
    return thread, results


def format_file_count(file_count):
    return f"{file_count} file" if file_count == 1 else f"{file_count} files"


def format_runtime_minutes(seconds):
    return f"{seconds / 60:.1f} min"


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"

    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min" if seconds == 0 else f"{minutes} min {seconds} s"

    hours, minutes = divmod(minutes, 60)
    return f"{hours} h" if minutes == 0 else f"{hours} h {minutes} min"


def hidden_result_outputs():
    return (
        gr.update(value="", visible=False),
        gr.update(value="", visible=False),
        gr.update(value="", visible=False),
        gr.update(value="", visible=False),
    )


def configure_gradio_port_range():
    """Let Gradio keep scanning when its default port range is full."""
    raw_port = os.getenv("PASSOMNI_FRONTEND_PORT") or os.getenv("GRADIO_SERVER_PORT")
    start_port = DEFAULT_FRONTEND_PORT
    if raw_port:
        try:
            start_port = int(raw_port)
        except ValueError:
            print(f"Invalid frontend port {raw_port!r}; using {DEFAULT_FRONTEND_PORT}")

    gradio_http_server.INITIAL_PORT_VALUE = start_port
    gradio_http_server.TRY_NUM_PORTS = FRONTEND_PORT_ATTEMPTS
    return start_port


# 2. Define the logic functions to pass into the layout
def process_flow(file_list, sensor_location, input_mode="Upload", directory="", run_directory="", retry_failed=True, request_id=None):
    start_time = time.monotonic()
    hidden = hidden_result_outputs()
    request_id = request_id or uuid.uuid4().hex
    root = Path(os.getenv("PASSOMNI_RUNS_DIR", str(Path(PROJECT_ROOT) / "backend" / "runs")))
    run_dir = Path(run_directory).expanduser().resolve() if run_directory else root.resolve() / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])

    last_progress = {}

    def update(label, percent=0, state=None, analytics=None):
        execution = last_progress.get('execution_elapsed_sec', time.monotonic() - start_time)
        clocks = (f"This execution {format_duration(execution)} · "
                  f"Cumulative processing {format_duration(last_progress.get('cumulative_processing_sec', execution))} · "
                  f"Calendar span {format_duration(last_progress.get('calendar_elapsed_sec', execution))}")
        return (gr.update(visible=False, interactive=False), state or {},
                gr.update(value=build_progress_html(percent, label, f"Run: {run_dir.name}",
                          clocks, show_elapsed=True), visible=True),
                *(analytics or hidden), str(run_dir), request_id)

    try:
        metadata_path = run_dir / 'run.json'
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            input_dir = directory.strip() if input_mode == 'Directory' and directory.strip() else metadata['input_dir']
        elif input_mode == 'Directory':
            input_dir = str(Path(directory.strip()).expanduser().resolve()) if directory.strip() else ''
            if not input_dir or not Path(input_dir).is_dir():
                raise ValueError('Enter an existing input directory')
        else:
            uploaded = [file_list] if isinstance(file_list, str) else list(file_list or [])
            if not uploaded:
                raise ValueError('Select files to upload, or use Directory mode')
            # Keep uploads inside the persistent run so interrupted jobs can resume.
            if (run_dir / 'inputs').exists():
                raise ValueError('This folder already contains staged inputs; use Directory mode with its inputs folder to recover, or choose a new run directory')
            _, input_dir, _ = stage_uploaded_files(uploaded, run_dir=run_dir)
        yield update('Starting or resuming batch')
        existing = get_run_state(run_dir)
        reconnecting = bool(existing.get('active'))
        if reconnecting:
            request_id = existing['request_id']
            last_progress = existing
            worker = result_queue = None
        else:
            worker, result_queue = start_inference_worker(input_dir, sensor_location,
                    run_dir=str(run_dir), request_id=request_id, retry_failed=retry_failed)
        while reconnecting or worker.is_alive():
            details = get_run_progress(request_id)
            if details:
                last_progress = details
            completed, total = last_progress.get('completed', 0), last_progress.get('total', 0)
            eta = last_progress.get('eta_sec')
            current = Path(last_progress['current_file']).name if last_progress.get('current_file') else 'Preparing'
            status = 'Stopping after current participant' if last_progress.get('stop_requested') else current
            stage = last_progress.get('stage', 'Preparing')
            heartbeat = last_progress.get('heartbeat_at') or 'waiting for first update'
            connection = '' if details else ' · Connection unavailable; backend status unconfirmed'
            yield update(f"{completed}/{total} finished · {status} · {stage} · Last backend update {heartbeat} · ETA {format_duration(eta) if eta is not None else 'estimating'}{connection}",
                         last_progress.get('percent', 0))
            if reconnecting and details and not details.get('active', True):
                break
            time.sleep(PROGRESS_POLL_SECONDS)
        results = get_run_result(request_id) if reconnecting else result_queue.get()
        final_progress = get_run_progress(request_id)
        last_progress = final_progress or last_progress
        failures = results.get('failures') or last_progress.get('failures', [])
        failure_text = '; '.join(f"{Path(row['source_file']).name} [{row.get('failed_stage', '')}]: {row['error']} (log: {row.get('error_log', '')})" for row in failures[:5])
        if results.get('status') not in {'success', 'partial_success', 'stopped'}:
            raise RuntimeError((results.get('error') or 'Processing failed') + (' · ' + failure_text if failure_text else ''))
        state = {'data': results.get('data', []), 'runtime': results['runtime'],
                 'warning': results.get('warning', ''), 'manifest_path': results.get('manifest_path'),
                 'metadata': {'sensor': sensor_location, 'file_count': last_progress.get('total', 0),
                              'runtime_minutes': format_runtime_minutes(last_progress.get('execution_elapsed_sec', results['runtime'])),
                              'success_count': results.get('success_count', 0),
                              'failed_count': results.get('failed_count', 0)}}
        analytics = show_analytics_flow(state) if results['data'] else hidden
        label = results.get('warning') or 'Analysis completed successfully'
        if failure_text:
            label += ' · ' + failure_text
        yield update(label, final_progress.get('percent', 100), state, analytics)
    except Exception as exc:
        yield update(f"{type(exc).__name__}: {exc}. Run directory: {run_dir}", last_progress.get('percent', 0))


def stop_flow(request_id):
    return gr.update(value=build_progress_html(0, request_stop(request_id), 'Stop request'), visible=True)


def show_analytics_flow(state_data):
    if not state_data or "data" not in state_data:
        return (
            gr.update(value="<div>No data available.</div>", visible=True),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
        )
    
    df = pd.DataFrame(state_data["data"])
    dataset_summary = build_dataset_summary_html(df, state_data.get("metadata", {}))
    kpi = build_kpi_html(df, state_data["runtime"], state_data.get("metadata", {}))
    bar = build_bar_chart_html(df)
    gauge = build_gauge_html(df)
    return (
        gr.update(value=dataset_summary, visible=True),
        gr.update(value=kpi, visible=True),
        gr.update(value=bar, visible=True),
        gr.update(value=gauge, visible=True),
    )

def reset_flow():
    hidden_dataset, hidden_kpi, hidden_bar, hidden_gauge = hidden_result_outputs()
    return [
        gr.update(value=None), # input_dir
        hidden_dataset,
        hidden_kpi,
        hidden_bar,
        hidden_gauge,
        gr.update(visible=False), # show_results_btn
        gr.update(interactive=True), # start_btn
        {}, # state
        gr.update(value="", visible=False), # progress_output
        gr.update(value="Wrist"), # sensor_dropdown
    ]

# 3. Build UI
app = build_app_ui(
    process_fn=process_flow, 
    show_analytics_fn=show_analytics_flow, 
    reset_fn=reset_flow,
    stop_fn=stop_flow
)

if __name__ == "__main__":
    install_hard_interrupt_handler()
    start_port = configure_gradio_port_range()
    print(
        "Starting PASSomni frontend; trying ports "
        f"{start_port}-{start_port + FRONTEND_PORT_ATTEMPTS - 1}",
        flush=True,
    )
    app.launch(theme=APP_THEME, css=APP_CSS, footer_links=[])
