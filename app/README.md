# PASSomni desktop application

PASSomni is a desktop application that analyses raw wearable accelerometer files on your own computer. It runs a local server (FastAPI) and opens a dashboard (Gradio) in your web browser. No data leave your computer.

## Using PASSomni

Download the build for your system from the [Releases page](https://github.com/SydneyBioX/PASSomni/releases). Each build (about 1.5 GB) contains everything PASSomni needs, including the analysis models and a Java runtime, so nothing else needs installing. Download only the file for your operating system.

- **Windows:** 64-bit Windows.
- **macOS:** Apple Silicon Macs only (M1 or later). To check, open the Apple menu, choose **About This Mac** and look for "Apple M" next to **Chip**.

### Install on Windows

1. Save the ZIP somewhere with a short path, such as your Desktop or `C:\`.
2. Extract it. The ZIP holds thousands of small files, so Windows' built-in **Extract All** can take 10 minutes or more; [7-Zip](https://www.7-zip.org) (right-click, **7-Zip**, **Extract Here**) is much faster.
3. Open the extracted `PASSomni` folder and double-click `PASSomni.exe`. Keep `PASSomni.exe` next to the `_internal` folder; the app will not start if they are separated.
4. PASSomni is not signed by a registered publisher, so Windows may show "Windows protected your PC". Select **More info**, then **Run anyway**. If Windows Firewall asks about network access, select **Allow**: the app only uses a connection within your own computer.

### Install on macOS

1. Double-click the ZIP to extract `PASSomni.app`, and optionally move it to **Applications**.
2. The first time, right-click (or Control-click) `PASSomni.app`, choose **Open**, then select **Open** again. macOS blocks apps from unidentified developers on a plain double-click. After this, it opens normally.

### Run an analysis

1. Launch PASSomni. The first start can take a few minutes while the models load, and nothing appears until the dashboard opens in your default web browser. If it does not open, go to <http://127.0.0.1:7860> (or 7861, 7862 and so on if that port was in use).
2. Choose the wear location (wrist or thigh) and select the folder of recordings. All files in one run must come from the same wear location.
3. Select **Start**. Processing reads each file, preprocesses it and runs the models; large files can take several minutes each, and longer without a GPU.
4. When processing finishes, select **Show Analytics** to open the dashboard.

### Stop PASSomni

Closing the browser tab does not stop PASSomni; it keeps running in the background. To stop it:

- **Windows:** open Task Manager (Ctrl + Shift + Esc), go to **Details**, and end every `PASSomni.exe` process.
- **macOS:** open Activity Monitor, search for PASSomni and quit each PASSomni process, or run `pkill -f PASSomni` in Terminal.

**Supported files:** Axivity (`.cwa`), ActiGraph (`.gt3x`), GENEActiv (`.bin`), activPAL (`.datx`), and CSV (`.csv`, `.csv.gz`) or NumPy (`.npy`, `.npz`) files of tri-axial acceleration.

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
