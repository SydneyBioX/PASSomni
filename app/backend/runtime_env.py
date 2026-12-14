import os
import tempfile


def configure_runtime_environment():
    cache_dir = os.path.join(tempfile.gettempdir(), "passomni_matplotlib")
    os.environ.setdefault("MPLCONFIGDIR", cache_dir)
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
    _patch_pandas_to_numpy_for_actipy()


def _patch_pandas_to_numpy_for_actipy():
    """Keep ActiPy compatible with Pandas 3 Copy-on-Write arrays."""
    try:
        import pandas as pd
    except Exception:
        return

    original = pd.DataFrame.to_numpy
    if getattr(original, "_passomni_writable_copy_patch", False):
        return

    def to_numpy_writable(self, *args, **kwargs):
        values = original(self, *args, **kwargs)
        if kwargs.get("copy", False) or values.flags.writeable:
            return values
        return values.copy()

    to_numpy_writable._passomni_writable_copy_patch = True
    to_numpy_writable._passomni_original = original
    pd.DataFrame.to_numpy = to_numpy_writable
