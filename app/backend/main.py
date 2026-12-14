import contextlib
import importlib.util
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import gc
import os
import signal
import socket
import sys
import tempfile
import time
import traceback
import threading
import uuid
from pathlib import Path
from starlette.concurrency import run_in_threadpool
import uvicorn
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.algorithms import run_sensor_algorithm, batch
from backend.algorithms.common import AlgorithmConfig, AlgorithmContext, sensor_key

# The public source ships a placeholder algorithms package; the desktop builds
# include the real one, which does not define these names.
import backend.algorithms as _algorithms
ALGORITHMS_AVAILABLE = getattr(_algorithms, "ALGORITHMS_AVAILABLE", True)
ALGORITHMS_UNAVAILABLE_MESSAGE = getattr(_algorithms, "UNAVAILABLE_MESSAGE", "")

# CUDA_VISIBLE_DEVICES=0 python desktop_app.py

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_backend_dir():
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return os.path.join(bundle_root, "backend")
    return os.path.dirname(os.path.abspath(__file__))


BACKEND_DIR = get_backend_dir()

CHECKPOINT_PATH_1 = os.path.join(BACKEND_DIR, "params", "models", "Wrist", "Capture24_Wrist.ckpt")
CHECKPOINT_PATH_2 = None
WINSEC = 10
SAMPLE_RATE = 100
N_JOBS = 2
SUPPORTED_INPUT_EXTENSIONS = (".cwa", ".gt3x", ".csv", ".csv.gz", ".npy", ".npz", ".bin", ".datx")
REQUIRED_ALGORITHM_PACKAGES = ("actipy",)

DEFAULT_BACKEND_PORT = 8000
PORT_SCAN_ATTEMPTS = 100
LOCAL_HOST = "127.0.0.1"
GRACEFUL_SHUTDOWN_SECONDS = 2


def install_hard_interrupt_handler():
    def exit_now(signum, _frame):
        print(f"\nPASSomni backend stopped by signal {signum}.", flush=True)
        os._exit(128 + signum)

    signal.signal(signal.SIGINT, exit_now)
    signal.signal(signal.SIGTERM, exit_now)


def get_start_port():
    """Allow deployments to choose a preferred backend port."""
    raw_port = os.getenv("PASSOMNI_BACKEND_PORT", str(DEFAULT_BACKEND_PORT))
    try:
        return int(raw_port)
    except ValueError:
        print(f"Invalid PASSOMNI_BACKEND_PORT={raw_port!r}; using {DEFAULT_BACKEND_PORT}")
        return DEFAULT_BACKEND_PORT


def find_available_socket(start_port=None, attempts=PORT_SCAN_ATTEMPTS):
    """Reserve and return the first available localhost socket."""
    if start_port is None:
        start_port = get_start_port()

    for port in range(start_port, start_port + attempts):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((LOCAL_HOST, port))
            sock.listen()
        except OSError:
            sock.close()
            continue
        return port, sock
    raise RuntimeError(
        f"No available backend port found between "
        f"{start_port} and {start_port + attempts - 1}"
    )


def publish_backend_url(port):
    """Tell the separately started frontend where this backend is running."""
    url_file = os.path.join(tempfile.gettempdir(), "actipass_backend_url.txt")
    backend_url = f"http://{LOCAL_HOST}:{port}"
    with open(url_file, "w", encoding="utf-8") as file:
        file.write(backend_url)
    return backend_url


class ProcessRequest(BaseModel):
    data_dir: str
    sensor_location: str = "Wrist"
    run_dir: str | None = None
    request_id: str | None = None
    retry_failed: bool = True


def build_algorithm_config():
    return AlgorithmConfig(
        backend_dir=BACKEND_DIR,
        checkpoint_path_1=CHECKPOINT_PATH_1,
        checkpoint_path_2=CHECKPOINT_PATH_2,
        sample_rate=SAMPLE_RATE,
        wrist_resample_rate=50,
        thigh_resample_rate=20,
        winsec=WINSEC,
        n_jobs=N_JOBS,
    )


def validate_input_dir(data_dir, run_dir=None):
    if not os.path.isdir(data_dir):
        raise HTTPException(status_code=400, detail=f"Input directory does not exist: {data_dir}")

    supported_files = []
    for root, _, files in os.walk(data_dir):
        for file_name in files:
            if file_name.lower().endswith(SUPPORTED_INPUT_EXTENSIONS):
                supported_files.append(os.path.join(root, file_name))

    if not supported_files:
        if run_dir and (Path(run_dir)/'run.json').is_file() and (Path(run_dir)/'manifest.csv').is_file():
            # A completed upload run intentionally releases verified staged copies.
            return []
        supported = ", ".join(SUPPORTED_INPUT_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"No supported input files found. Please upload {supported} files.",
        )

    return supported_files


def validate_algorithm_dependencies():
    missing = [
        package
        for package in REQUIRED_ALGORITHM_PACKAGES
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        packages = ", ".join(missing)
        raise HTTPException(
            status_code=500,
            detail=(
                f"Missing Python package(s): {packages}. "
                "Start PASSomni with ./run_desktop.sh on macOS/Linux or "
                "run_desktop.bat on Windows, or install requirements into the "
                "Python environment running this app."
            ),
        )


def dataframe_records_for_json(dataframe):
    """Convert pandas missing/non-finite values to JSON-safe nulls."""
    clean = dataframe.replace([np.inf, -np.inf], np.nan)
    clean = clean.astype(object).where(pd.notna(clean), None)
    return clean.to_dict(orient="records")


def batch_response_status(success_count, partial_count, failed_count, manifest_path):
    usable_count = success_count + partial_count
    if usable_count == 0:
        return (
            "error",
            f"No files produced usable results. See manifest: {manifest_path}",
        )
    if partial_count or failed_count:
        return (
            "partial_success",
            f"Completed with {partial_count} partial and {failed_count} failed file(s). "
            f"See manifest: {manifest_path}",
        )
    return "success", ""


@app.get("/health")
async def health():
    return {"status": "ok"}


# The existing request worker performs inference. These events only control
# participant boundaries; no additional job system is needed.
ACTIVE_RUNS = {}
INFERENCE_LOCK = threading.Lock()
RUNS_ROOT = Path(os.getenv("PASSOMNI_RUNS_DIR", str(Path(BACKEND_DIR) / "runs")))


@app.get("/runs/{request_id}")
def run_progress(request_id: str):
    state = ACTIVE_RUNS.get(request_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Run request has not started")
    result = batch.progress(state["run_dir"])
    if 'started_monotonic' in state:
        result['execution_elapsed_sec'] = state.get('finished_monotonic', time.monotonic()) - state['started_monotonic']
    result.update(active=state["active"], stop_requested=state["stop"].is_set(),
                  error=state.get("error", ""))
    return result


@app.get('/run-state')
def find_run_state(run_dir: str):
    """Reconnect a browser to this process's existing request without rerunning it."""
    directory = str(Path(run_dir).expanduser().resolve())
    for request_id, state in list(ACTIVE_RUNS.items()):
        if state['run_dir'] == directory and state['active']:
            return dict(request_id=request_id, **run_progress(request_id))
    return dict(active=False, **batch.progress(directory))


@app.get('/runs/{request_id}/result')
def run_result(request_id: str):
    state = ACTIVE_RUNS.get(request_id)
    if state is None:
        raise HTTPException(status_code=404, detail='Request not found; resume using its run directory')
    if state['active']:
        raise HTTPException(status_code=409, detail='Request is still active')
    return state.get('result') or dict(status='error', error=state.get('error', 'Run ended without a result'),
                                     run_dir=state['run_dir'])


@app.post("/runs/{request_id}/stop")
def stop_run(request_id: str):
    state = ACTIVE_RUNS.get(request_id)
    if state is None or not state["active"]:
        raise HTTPException(status_code=404, detail="No active run for this request")
    state["stop"].set()
    return {"status": "stopping", "message": "Stop requested; the current participant will finish and be saved."}


@app.post("/run-inference")
async def run_inference(request: ProcessRequest):
    if not ALGORITHMS_AVAILABLE:
        raise HTTPException(status_code=503, detail=ALGORITHMS_UNAVAILABLE_MESSAGE)
    validate_input_dir(request.data_dir, request.run_dir)
    validate_algorithm_dependencies()
    try:
        selected_sensor = sensor_key(request.sensor_location)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    request_id = request.request_id or uuid.uuid4().hex
    run_dir = (Path(request.run_dir).expanduser().resolve() if request.run_dir else
               RUNS_ROOT.resolve() / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]))
    if not INFERENCE_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An inference run is already active; stop it or wait for completion")
    state = {"run_dir": str(run_dir), "active": True, "stop": threading.Event(),
             'started_monotonic': time.monotonic()}
    ACTIVE_RUNS[request_id] = state
    start_time = time.monotonic()
    try:
        context = AlgorithmContext(data_dir=request.data_dir, mid_dir=str(run_dir / "middle"),
                                   output_root=str(run_dir), config=build_algorithm_config())
        result = await run_in_threadpool(batch.run_batch, context, selected_sensor, run_dir,
                                        retry_failed=request.retry_failed, stop_event=state["stop"])
        status, warning = batch_response_status(result["success_count"], 0, result["failed_count"], result["manifest_path"])
        if result["stopped"]:
            status, warning = "stopped", "Stopped at participant boundary. Reuse this run directory to resume."
        response = dict(status=status, runtime=round(time.monotonic() - start_time, 2),
                    request_id=request_id, run_id=result["run_id"], run_dir=str(run_dir),
                    sensor_location=request.sensor_location, algorithm=result["algorithm"],
                    data=dataframe_records_for_json(result["data"]),
                    output_dir=str(run_dir), results_path=result["results_path"],
                    detailed_path=result["results_path"], detailed_paths=result["detailed_paths"],
                    summary_path=result["summary_path"], manifest_path=result["manifest_path"],
                    success_count=result["success_count"], partial_count=0,
                    failed_count=result["failed_count"], pending_count=result["pending_count"],
                    diagnostics_dir=result.get('diagnostics_dir', ''), failures=result.get('failures', []),
                    warning=warning, error=warning if status == "error" else "")
        state['result'] = response
        return response
    except Exception as exc:
        state["error"] = str(exc)
        traceback.print_exc()
        diagnostics = batch._diagnostics_directory(run_dir)
        with (diagnostics / 'api-error.log').open('a', encoding='utf-8') as handle:
            handle.write(traceback.format_exc() + '\n')
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        state['finished_monotonic'] = time.monotonic()
        state["active"] = False
        INFERENCE_LOCK.release()
        gc.collect()


if __name__ == "__main__":
    install_hard_interrupt_handler()
    port, server_socket = find_available_socket()
    backend_url = publish_backend_url(port)
    print(f"Backend available at {backend_url}", flush=True)
    config = uvicorn.Config(
        "backend.main:app",
        host=LOCAL_HOST,
        port=port,
        reload=False,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )
    server = uvicorn.Server(config)
    server.capture_signals = contextlib.nullcontext
    try:
        server.run(sockets=[server_socket])
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server_socket.close()
        except OSError:
            pass
