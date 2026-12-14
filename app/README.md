# PASSomni desktop application (open edition)

PASSomni analyses raw wearable accelerometer files on your own computer. It runs a local server (FastAPI) and opens a dashboard (Gradio) in your web browser. No data leave your computer.

This folder is the **open edition** of PASSomni: the complete application, free for non-commercial use.

| | Open edition (this repository) | Full edition (on request) |
|---|---|---|
| Wrist activity: sleep, sitting, standing, walking, stair climbing, running, cycling | ✓ | ✓ |
| Thigh activity: sitting, standing, walking, stair climbing, running, cycling | ✓ | ✓ |
| Thigh sleep | – | ✓ |
| Energy expenditure (kJ/kg/min) | ✓ | ✓ |
| Wrist step count, thigh cadence | ✓ | ✓ |
| Dashboard, participant summaries, 10-second tables, run manifest | ✓ | ✓ |

The full edition adds a thigh sleep model. It is available to research collaborators under a licence agreement; please contact the corresponding authors.

## Install and run

You need Python 3.11 or later and a Java runtime (version 8 or later, used to read ActiGraph `.gt3x` files). A GPU is used automatically if one is available; otherwise PASSomni runs on the CPU, which is slower.

```bash
git clone https://github.com/SydneyBioX/PASSomni.git
cd PASSomni/app
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_models.py            # about 950 MB, checked against SHA-256 checksums
python desktop_app.py
```

`download_models.py` fetches `PASSomni-open-models-v1.0.0.zip` from the [GitHub Release](https://github.com/SydneyBioX/PASSomni/releases) and installs the models into `backend/params/models/`. If you have already downloaded the ZIP, run `python download_models.py --zip PASSomni-open-models-v1.0.0.zip`.

The dashboard opens in your web browser at <http://127.0.0.1:7860> (or the next free port). Loading the models can take a few minutes the first time.

## Run an analysis

1. Choose the wear location (wrist or thigh). Under **Input mode**, either upload a folder of recordings or choose **Directory** and type the path of a folder on this computer, which avoids copying large cohorts. All files in one run must come from the same wear location.
2. Select **Start**. Each file is read, preprocessed and classified; large files can take several minutes each without a GPU.
3. When processing finishes, select **Show Analytics** to see the summary cards, the time in each activity, and each activity's share of the analysed time.

**Supported files:** Axivity (`.cwa`), ActiGraph (`.gt3x`), GENEActiv (`.bin`), and CSV (`.csv`, `.csv.gz`) or NumPy (`.npy`, `.npz`) files of tri-axial acceleration. activPAL `.datx` files are not supported in the open edition; export them to CSV with the activPAL software first.

**Preprocessing:** with [actipy](https://github.com/OxWearables/actipy), each recording is calibrated to local gravity, low-pass filtered at 20 Hz and resampled to 50 Hz; periods with no movement for at least 90 minutes are flagged as non-wear. Signals are analysed in 10-second windows.

## Outputs

Each run is saved in its own folder, `backend/runs/<date-time>-<id>/` (set the `PASSOMNI_RUNS_DIR` environment variable to save runs elsewhere):

| File | Contents |
|---|---|
| `participants/<file>.csv` | One row per 10-second window: time, non-wear flag, activity, energy expenditure, and steps (wrist) or cadence (thigh) |
| `summary.csv` | Per-participant time in each activity, mean energy expenditure, and step or cadence summaries |
| `manifest.csv` | Every input file found, with its status (`success`, `failed` or `pending`) |
| `run.json` | Run metadata and progress |

Files are processed independently: a failed file is retried once and recorded in the manifest without stopping the rest of the run. To resume a stopped or interrupted run, enter its folder under **Run directory** and start again; finished files are skipped.

## Stop PASSomni

Closing the browser tab does not stop PASSomni. Press Ctrl+C in the terminal where you started it, or close that terminal.

## Folder contents

```
desktop_app.py           # Starts the local server and opens the dashboard
download_models.py       # Downloads and verifies the model files
backend/
  main.py                # FastAPI server: run requests, progress and results
  dashboard_config.yml   # Preprocessing, model and output settings
  algorithms/            # Reading, preprocessing, activity, energy expenditure, steps, cadence
  params/normalize/      # Normalisation parameters for each model
frontend/                # Gradio dashboard
demo/                    # Notebook running the pipeline step by step
tests/                   # Unit tests: python -m unittest tests/inference/test_batch_outputs.py
```

The activity models were trained with the code in [`../training`](../training).

## Licence

PASSomni code in this folder is released under the [PolyForm Noncommercial 1.0.0](../LICENSE) licence, and the PASSomni models under the same terms. Bundled third-party code keeps its own licence:

- `backend/algorithms/stepcount/`: wrist step count adapted from [OxWearables stepcount](https://github.com/OxWearables/stepcount), with its model and an offline copy of [ssl-wearables](https://github.com/OxWearables/ssl-wearables). Copyright © 2023, University of Oxford; University of Oxford Academic Use Licence.
- `backend/algorithms/gt3x_java/`: ActiGraph decoder derived from actipy. Copyright © 2022, University of Oxford; University of Oxford Academic Use Licence.

These Oxford components are for academic, non-commercial research only.
