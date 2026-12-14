# PASSomni desktop application

PASSomni is a desktop application that analyses raw wearable accelerometer files on your own computer. It runs a local server (FastAPI) and opens a dashboard (Gradio) in your web browser. No data leave your computer.

## Using PASSomni

Download the build for your system from the [Releases page](https://github.com/SydneyBioX/PASSomni/releases). The build contains everything needed to run PASSomni, including the analysis models, so nothing else needs installing (except Java for ActiGraph `.gt3x` files; see below).

1. Extract the ZIP file and launch PASSomni.
2. The first launch takes 60–90 seconds while the models load. The dashboard then opens in your default web browser.
3. Choose the wear location (wrist or thigh) and select the folder of recordings. All files in one run must come from the same wear location.
4. When processing finishes, select **Show Analytics** to open the dashboard.

**Supported files:** Axivity (`.cwa`), ActiGraph (`.gt3x`), GENEActiv (`.bin`), activPAL (`.datx`), and CSV (`.csv`, `.csv.gz`) or NumPy (`.npy`, `.npz`) files of tri-axial acceleration. Reading `.gt3x` files needs a Java runtime (version 8 or later).

**Outputs:** each run writes three CSV files for the selected wear location:

| File | Contents |
|---|---|
| `<sensor>_10s_results.csv` | One row per 10-second window: activity, non-wear flag, energy expenditure, and steps (wrist) or cadence (thigh) |
| `<sensor>_summary.csv` | Per-participant summary of time in each activity, energy expenditure and steps |
| `<sensor>_manifest.csv` | Every input file found, with its status: `success`, `partial` or `failed` |

Files are processed independently: a failed file is retried once and recorded in the manifest without stopping the rest of the run.

## What is in this folder

This folder contains the public source for the application's interface:

```
desktop_app.py              # Starts the local server and opens the dashboard
backend/main.py             # FastAPI server: run requests, progress and results
backend/desktop_instance.py # Single-instance handling for the desktop app
backend/algorithms/
  __init__.py               # Placeholder: the analysis algorithms are not public (see below)
  common.py                 # Interface between the server and the algorithms
  gt3x_reader.py            # Buffered ActiGraph .gt3x reader
  gt3x_java/                # Java decoder for .gt3x (University of Oxford Academic Use Licence)
frontend/                   # Gradio dashboard: inputs, progress, summary cards and charts
```

**The analysis algorithms are not included in the public source.** The activity-recognition, energy-expenditure, step-count and cadence algorithms and their trained models are distributed only inside the desktop builds. Running the interface from source starts the server and dashboard, but analyses report that the algorithms are unavailable.

The code used to train and evaluate the activity-recognition models is in [`../training`](../training).

## Running the interface from source

```bash
cd app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python desktop_app.py
```

## Licence

The PASSomni code in this folder is released under the [PolyForm Noncommercial 1.0.0](../LICENSE) licence. The `.gt3x` decoder in `backend/algorithms/gt3x_java/` is derived from actipy and is covered by the University of Oxford Academic Use Licence in [`gt3x_java/LICENSE.md`](backend/algorithms/gt3x_java/LICENSE.md) (Copyright © 2022, University of Oxford).
