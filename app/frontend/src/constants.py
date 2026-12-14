import os
import tempfile
import requests
import time


BACKEND_URL_FILE = os.path.join(tempfile.gettempdir(), "actipass_backend_url.txt")
DESKTOP_PORT_START = 7860
DESKTOP_PORT_ATTEMPTS = 200
BACKEND_PORT_START = 8000
BACKEND_PORT_ATTEMPTS = 100
BACKEND_HEALTH_TIMEOUT = 0.4


def is_backend_available(url):
    try:
        response = requests.get(f"{url}/health", timeout=BACKEND_HEALTH_TIMEOUT)
        return response.ok
    except requests.RequestException:
        return False


def candidate_backend_urls():
    env_url = os.getenv("PASSOMNI_BACKEND_URL")
    if env_url:
        yield env_url.rstrip("/")

    try:
        with open(BACKEND_URL_FILE, encoding="utf-8") as file:
            backend_url = file.read().strip()
        if backend_url.startswith(("http://", "https://")):
            yield backend_url.rstrip("/")
    except OSError:
        pass

    for port in range(DESKTOP_PORT_START, DESKTOP_PORT_START + DESKTOP_PORT_ATTEMPTS):
        yield f"http://127.0.0.1:{port}"

    for port in range(BACKEND_PORT_START, BACKEND_PORT_START + BACKEND_PORT_ATTEMPTS):
        yield f"http://127.0.0.1:{port}"

_cached_backend_url = None
_last_discovery = -float('inf')


def invalidate_backend_url():
    global _cached_backend_url, _last_discovery
    if _cached_backend_url is not None:
        _cached_backend_url = None
        _last_discovery = -float('inf')


def get_backend_url():
    """Find a running backend without falling back to an unavailable URL."""
    global _cached_backend_url, _last_discovery
    explicit = os.getenv('PASSOMNI_BACKEND_URL')
    if explicit:
        return explicit.rstrip('/')
    if _cached_backend_url:
        return _cached_backend_url
    now = time.monotonic()
    if now - _last_discovery < 10:
        return None
    _last_discovery = now
    seen = set()
    for backend_url in candidate_backend_urls():
        if time.monotonic() - now > 2:
            break
        if backend_url in seen:
            continue
        seen.add(backend_url)
        if is_backend_available(backend_url):
            _cached_backend_url = backend_url
            return backend_url

    return None


TIMEOUT = 36 * 60 * 60

ACTIVITY_LABELS = {
    "sit-stand": "Sit-Stand",
    "sleep": "Sleep",
    "sleeping": "Sleeping",
    "vehicle": "Vehicle",
    "walking": "Walking",
    "bicycling": "Bicycling",
    "cycling": "Cycling",
    "stair_walking": "Stair Walking",
    "stair walking": "Stair Walking",
    "running": "Running",
    "sitting": "Sitting",
    "standing": "Standing",
    "mixed": "Mixed",
    "thigh_cadence": "Thigh Cadence",
    "other": "Other",
    "unknown": "Unknown",
}

ACTIVITY_COLORS = {
    "sit-stand": "#7C3AED",
    "sleep": "#2563EB",
    "sleeping": "#2563EB",
    "vehicle": "#D97706",
    "walking": "#EA580C",
    "bicycling": "#16A34A",
    "cycling": "#16A34A",
    "stair_walking": "#7C3AED",
    "stair walking": "#7C3AED",
    "running": "#DC2626",
    "sitting": "#0891B2",
    "standing": "#0D9488",
    "mixed": "#64748B",
    "thigh_cadence": "#0F766E",
    "other": "#64748B",
    "unknown": "#94A3B8",
}
