import contextlib
import os
import signal
import socket
import threading
import time
import webbrowser

import gradio as gr
import uvicorn
from fastapi import Header, HTTPException
from fastapi.responses import RedirectResponse

from backend.main import app as fastapi_app
from backend.main import publish_backend_url
from backend.main import ACTIVE_RUNS
from backend.desktop_instance import DesktopInstance, INSTANCE_PATH
from frontend.app import app as gradio_app
from frontend.src.layout import APP_CSS, APP_THEME


DEFAULT_DESKTOP_PORT = 7860
DESKTOP_PORT_ATTEMPTS = 200
GRADIO_PATH = "/dashboard"
LOCAL_HOST = "127.0.0.1"
GRACEFUL_SHUTDOWN_SECONDS = 2


def install_shutdown_handler(server):
    """Finish the active participant before closing the owned desktop server."""
    shutdown_requested = threading.Event()

    def finish_then_exit():
        while any(state.get("active") for state in list(ACTIVE_RUNS.values())):
            time.sleep(0.1)
        server.should_exit = True

    def stop_after_participant(signum, _frame):
        for state in list(ACTIVE_RUNS.values()):
            if state.get("active"):
                state["stop"].set()
        if not shutdown_requested.is_set():
            shutdown_requested.set()
            print(f"\nPASSomni received signal {signum}; finishing the current participant before shutdown.", flush=True)
            threading.Thread(target=finish_then_exit, daemon=True).start()

    signal.signal(signal.SIGINT, stop_after_participant)
    signal.signal(signal.SIGTERM, stop_after_participant)


def get_start_port():
    raw_port = os.getenv("PASSOMNI_DESKTOP_PORT") or os.getenv("GRADIO_SERVER_PORT")
    if not raw_port:
        return DEFAULT_DESKTOP_PORT

    try:
        return int(raw_port)
    except ValueError:
        print(f"Invalid desktop port {raw_port!r}; using {DEFAULT_DESKTOP_PORT}")
        return DEFAULT_DESKTOP_PORT


def find_available_socket(start_port=None, attempts=DESKTOP_PORT_ATTEMPTS):
    if start_port is None:
        start_port = get_start_port()

    for port in range(start_port, start_port + attempts):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt":
                # Windows SO_REUSEADDR can bind a port owned by another process.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((LOCAL_HOST, port))
            sock.listen()
        except OSError:
            sock.close()
            continue
        return port, sock

    raise RuntimeError(
        f"No available PASSomni port found between "
        f"{start_port} and {start_port + attempts - 1}"
    )


@fastapi_app.get("/", include_in_schema=False)
async def desktop_root():
    return RedirectResponse(GRADIO_PATH)


DESKTOP_INSTANCE = None


@fastapi_app.get(INSTANCE_PATH, include_in_schema=False)
async def desktop_identity(x_passomni_instance: str | None = Header(default=None)):
    payload = DESKTOP_INSTANCE.health_payload(x_passomni_instance) if DESKTOP_INSTANCE else None
    if payload is None:
        raise HTTPException(status_code=404, detail="No matching desktop instance")
    return payload


app = gr.mount_gradio_app(
    fastapi_app,
    gradio_app,
    path=GRADIO_PATH,
    theme=APP_THEME,
    css=APP_CSS,
    footer_links=[],
)


def open_browser_later(url, delay=1.0):
    if os.getenv("PASSOMNI_NO_BROWSER"):
        return

    if delay <= 0:
        webbrowser.open(url)
        return

    timer = threading.Timer(delay, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()


def main():
    global DESKTOP_INSTANCE
    with DesktopInstance() as instance:
        existing_url = instance.acquire_or_reuse()
        if existing_url:
            print(f"Reusing running PASSomni desktop app at {existing_url}", flush=True)
            open_browser_later(existing_url, delay=0)
            return
        port, server_socket = find_available_socket()
        try:
            instance.publish(port)
            DESKTOP_INSTANCE = instance
            base_url = f"http://{LOCAL_HOST}:{port}"
            dashboard_url = f"{base_url}{GRADIO_PATH}"
            os.environ["PASSOMNI_BACKEND_URL"] = base_url
            publish_backend_url(port)
            print(f"PASSomni desktop app available at {dashboard_url}", flush=True)
            open_browser_later(dashboard_url)
            config = uvicorn.Config(app, host=LOCAL_HOST, port=port, reload=False,
                                    timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS)
            server = uvicorn.Server(config)
            server.capture_signals = contextlib.nullcontext
            install_shutdown_handler(server)
            server.run(sockets=[server_socket])
        finally:
            DESKTOP_INSTANCE = None
            server_socket.close()


if __name__ == "__main__":
    main()
