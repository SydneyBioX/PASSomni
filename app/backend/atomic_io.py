"""Closed-file atomic commits, with bounded retries for transient sharing locks."""
from contextlib import contextmanager
import errno
import logging
import os
from pathlib import Path
import tempfile
import time

LOGGER = logging.getLogger(__name__)


class AtomicCommitError(RuntimeError):
    """A result/state file could not be committed; processing must stop."""


def _recoverable_replace_error(error):
    # Windows reports access denied for both sharing conflicts and permissions.
    # Retry briefly, then expose the original error instead of guessing which.
    winerror = getattr(error, "winerror", None)
    if winerror is not None:
        return winerror in {5, 32, 33}
    if os.name == "nt":
        return error.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
    return error.errno in {errno.EBUSY, errno.ETXTBSY}


def replace_with_retry(source, destination, *, max_attempts=6,
                       initial_delay=0.05, max_delay=0.8):
    """Keep the old destination intact until one os.replace succeeds.

    The default wait budget is 1.55 seconds. No destination deletion or
    non-atomic fallback is permitted, including after the retry budget expires.
    """
    if max_attempts < 1 or initial_delay < 0 or max_delay < 0:
        raise ValueError("Invalid atomic replacement retry policy")
    source, destination = Path(source), Path(destination)
    for attempt in range(1, max_attempts + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            recoverable = _recoverable_replace_error(error)
            if not recoverable or attempt == max_attempts:
                LOGGER.error("Atomic replacement failed for %s after %d attempt(s): %s",
                             destination, attempt, error)
                raise AtomicCommitError(
                    f"Cannot atomically commit {destination} after {attempt} attempt(s); "
                    f"the previous destination was not removed: {error}"
                ) from error
            delay = min(initial_delay * 2 ** (attempt - 1), max_delay)
            LOGGER.warning("Atomic replacement retry %d/%d for %s in %.3fs: %s",
                           attempt, max_attempts, destination, delay, error)
            time.sleep(delay)


@contextmanager
def atomic_path(destination):
    destination = Path(destination)
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.",
                                            suffix=".tmp", dir=destination.parent)
        temporary = Path(name)
        os.close(descriptor)
        yield temporary
        replace_with_retry(temporary, destination)
    except OSError as error:
        LOGGER.error("Cannot write atomic temporary file for %s: %s", destination, error)
        raise AtomicCommitError(
            f"Cannot write the temporary file for {destination}; "
            f"the previous destination was not removed: {error}"
        ) from error
    finally:
        try:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        except OSError as error:
            # Cleanup must not hide a commit failure or alter the destination.
            LOGGER.warning("Could not remove uncommitted temporary file %s: %s", temporary, error)
