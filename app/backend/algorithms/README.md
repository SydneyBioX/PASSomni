# Backend algorithms

The server runs the analysis through `registry.py`, `batch.py` and `dashboard_pipeline.py`.

- `batch.py` - finds input files, processes each one independently, retries failures once, and writes the manifest.
- `dashboard_pipeline.py` - runs inference for one wear location and writes the summary, 10-second and manifest tables.
- `dash_inference.py` - reads and preprocesses files (actipy), computes the shared STFT features, runs the activity models and the energy-expenditure models.
- `sensor_extensions.py` - adds wrist step count and thigh cadence to the 10-second results.
- `wrist/models.py` - Transformer model definitions (shared with `training/code/src/models.py`).
- `stepcount/` - wrist step count, adapted from OxWearables (University of Oxford Academic Use Licence).
- `thigh/FindCadenceN.py` - thigh cadence during ambulatory windows, adapted from Acti4/ActiPASS.
- `gt3x_reader.py`, `gt3x_java/` - buffered ActiGraph `.gt3x` decoder, derived from actipy (University of Oxford Academic Use Licence).
- `activpal_csv.py` - reads CSV exports and converts integer counts to g.

Model files are not stored in Git. Run `python download_models.py` from the `app` folder to fetch them from the GitHub Release (see `../../README.md`).
