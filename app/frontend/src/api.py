import requests
from frontend.src.constants import get_backend_url, invalidate_backend_url, TIMEOUT


def _error_detail(response):
    try:
        payload = response.json()
    except ValueError:
        return response.text or f"HTTP {response.status_code}"

    detail = payload.get("detail")
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg", item)) for item in detail)
    if detail:
        return str(detail)
    return f"HTTP {response.status_code}"


def trigger_inference(directory_path, sensor_location="Wrist", **options):
    try:
        backend_url = get_backend_url()
        if not backend_url:
            return {
                "status": "error",
                "error": "No PASSomni backend server is available. Restart the application and try again.",
            }

        response = requests.post(
            f"{backend_url}/run-inference",
            json={"data_dir": directory_path, "sensor_location": sensor_location, **options},
            timeout=(30, TIMEOUT)
        )
        if not response.ok:
            return {"status": "error", "error": _error_detail(response)}
        return response.json()
    except Exception as e:
        invalidate_backend_url()
        print(f"Backend Error: {e}")
        return {"status": "error", "error": str(e)}


def get_run_progress(request_id):
    try:
        response = requests.get(f"{get_backend_url()}/runs/{request_id}", timeout=5)
        return response.json() if response.ok else {}
    except requests.RequestException:
        invalidate_backend_url()
        return {}


def request_stop(request_id):
    if not request_id:
        return "No active run."
    try:
        response = requests.post(f"{get_backend_url()}/runs/{request_id}/stop", timeout=10)
        return response.json().get("message", _error_detail(response))
    except requests.RequestException as exc:
        invalidate_backend_url()
        return str(exc)


def get_run_state(run_dir):
    try:
        response = requests.get(f'{get_backend_url()}/run-state', params={'run_dir': str(run_dir)}, timeout=5)
        return response.json() if response.ok else {}
    except requests.RequestException:
        invalidate_backend_url()
        return {}


def get_run_result(request_id):
    try:
        response = requests.get(f'{get_backend_url()}/runs/{request_id}/result', timeout=10)
        return response.json() if response.ok else {'status': 'error', 'error': _error_detail(response)}
    except requests.RequestException as error:
        invalidate_backend_url()
        return {'status': 'error', 'error': str(error)}
