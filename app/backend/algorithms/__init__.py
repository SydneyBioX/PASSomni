"""PASSomni analysis algorithms (not included in the public source).

The activity-recognition, energy-expenditure, step-count and cadence
algorithms, and their trained models, are distributed only inside the
PASSomni desktop builds for Windows and macOS (see the GitHub Releases page).

This placeholder keeps the public interface importable: the desktop launcher,
the FastAPI server and the Gradio dashboard start normally, and any attempt to
run an analysis raises a clear error instead of an ImportError.
"""

ALGORITHMS_AVAILABLE = False

UNAVAILABLE_MESSAGE = _MESSAGE = (
    "The PASSomni analysis algorithms are not included in the public source "
    "code. Download the PASSomni desktop build for Windows or macOS from "
    "https://github.com/SydneyBioX/PASSomni/releases to analyse data."
)


class AlgorithmsUnavailable(RuntimeError):
    """Raised when an analysis is requested from the public source tree."""


def run_sensor_algorithm(*_args, **_kwargs):
    raise AlgorithmsUnavailable(_MESSAGE)


class _UnavailableBatch:
    """Stand-in for the private batch runner used by backend.main."""

    def __getattr__(self, _name):
        raise AlgorithmsUnavailable(_MESSAGE)


batch = _UnavailableBatch()

__all__ = ["run_sensor_algorithm", "batch", "AlgorithmsUnavailable", "ALGORITHMS_AVAILABLE", "UNAVAILABLE_MESSAGE"]
