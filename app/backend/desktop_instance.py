"""Per-user desktop ownership. Never terminates a process or trusts a port alone."""
import contextlib
import ctypes
import hmac
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
import urllib.error
import urllib.request

from backend.atomic_io import atomic_path

APPLICATION = "PASSomni-dashboard"
INSTANCE_PATH = "/_passomni/instance"


def instance_directory():
    override = os.getenv("PASSOMNI_INSTANCE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        root = Path(os.getenv("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return root / "PASSomni"
    root = Path(os.getenv("XDG_STATE_HOME", str(Path.home() / ".local" / "state")))
    return root / "passomni"


def process_identity(pid):
    """Return process creation identity, so a recycled PID does not match."""
    try:
        pid = int(pid)
        if pid <= 0:
            return None
        if os.name == "nt":
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            kernel.GetProcessTimes.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            try:
                creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
                if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                              ctypes.byref(kernel_time), ctypes.byref(user_time)):
                    return None
                return f"windows:{creation.dwHighDateTime}:{creation.dwLowDateTime}"
            finally:
                kernel.CloseHandle(handle)
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            start = stat.read_text().rsplit(")", 1)[1].split()[19]
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            return f"linux:{boot}:{start}"
        result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                                check=False, capture_output=True, text=True, timeout=2)
        return "posix:" + result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def verified_instance(record):
    """Challenge only localhost and require token, PID, and creation identity."""
    try:
        if record.get("application") != APPLICATION:
            return None
        pid, port = int(record["pid"]), int(record["port"])
        token, identity = record["token"], record["process_identity"]
        if not isinstance(token, str) or len(token) < 32 or not 1 <= port <= 65535:
            return None
        if not identity or process_identity(pid) != identity:
            return None
        base_url = f"http://127.0.0.1:{port}"
        request = urllib.request.Request(base_url + INSTANCE_PATH,
                                         headers={"X-PASSomni-Instance": token})
        # Bypass proxy environment variables for the local identity challenge.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=0.75) as response:
            payload = json.loads(response.read(4097))
        expected = {key: record[key] for key in ("application", "pid", "process_identity", "token")}
        if all(payload.get(key) == value for key, value in expected.items()):
            return base_url + "/dashboard"
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
        pass
    return None


class DesktopInstance:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else instance_directory()
        self.state_path = self.directory / "desktop-instance.json"
        self.handle = None
        self.record = None

    def acquire_or_reuse(self, wait_seconds=4.0):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.handle = (self.directory / ".desktop-instance.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                if not self.handle.read(1):
                    self.handle.write(b"0")
                    self.handle.flush()
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            self.handle = None
            deadline = time.monotonic() + wait_seconds
            while True:
                try:
                    record = json.loads(self.state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    record = {}
                url = verified_instance(record)
                if url:
                    return url
                if time.monotonic() >= deadline:
                    raise RuntimeError("A PASSomni desktop instance owns the startup lock but its identity "
                                       "could not be verified. It may still be starting or busy; no process "
                                       "was terminated. Retry after checking the existing app.")
                time.sleep(0.1)
        # An unlocked stale state is never reused, even if its old port answers.
        return None

    def publish(self, port):
        if self.handle is None:
            raise RuntimeError("Cannot publish an instance without owning its lock")
        identity = process_identity(os.getpid())
        if identity is None:
            raise RuntimeError("Cannot determine this process's creation identity")
        self.record = dict(application=APPLICATION, pid=os.getpid(), port=int(port),
                           process_identity=identity, token=secrets.token_hex(32))
        with atomic_path(self.state_path) as temporary:
            temporary.write_text(json.dumps(self.record), encoding="utf-8")

    def health_payload(self, challenge):
        if self.record is None or not isinstance(challenge, str):
            return None
        return dict(self.record) if hmac.compare_digest(challenge, self.record["token"]) else None

    def close(self):
        if self.handle is None:
            return
        try:
            if self.record is not None:
                try:
                    saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                    if saved.get("token") == self.record["token"]:
                        self.state_path.unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle, fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        self.close()
