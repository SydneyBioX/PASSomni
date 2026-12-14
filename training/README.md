# PASSomni: model training and evaluation code

This repository contains the code, model configurations, normalisation parameters and cross-validation results behind the activity-recognition models in **PASSomni**, an end-to-end platform for analysing wearable accelerometer data with interactive health dashboards.

> Kang J\*, Xu X\*, Torkel M, Willie E, Acquah A, Koemel N, Yang J, Stamatakis E, Ahmadi M\*. *PASSomni: An End-to-End Platform for Wearable Accelerometer Analytics and Interactive Health Dashboards.* (manuscript in preparation)
>
> \*Corresponding authors

PASSomni classifies 10-second windows of raw wrist or thigh accelerometer data into everyday behaviours (sleep, sitting, standing, walking, stair climbing, running, cycling) using a self-supervised Transformer adapted from MonoSelfPAB (Logacjov & Bach, 2024). This repository covers how those models were built:

1. **Pretraining (upstream).** A Transformer encoder learns movement patterns without labels by reconstructing masked parts of time-aligned wrist and thigh recordings from a Finnish cohort (N = 295).
2. **Fine-tuning (downstream).** Three classifiers are fine-tuned from the pretrained encoder:
   - a **CAPTURE-24 wrist** classifier (sit-stand, sleep, vehicle, walking, bicycling, mixed);
   - **Sydney wrist** and **Sydney thigh** classifiers (sitting, standing, walking, stair walking, running, cycling, other).
3. **Evaluation.** 5-fold cross-validation grouped by participant, plus cross-dataset transfer between CAPTURE-24 and the Sydney study, and between wrist and thigh placements.

Model architecture and training settings are listed in Supplementary Table S1 of the paper.

## Folder layout

```
code/
  Finland_process.py                    # Read/calibrate .cwa/.gt3x with actipy, pair wrist+thigh, make windows
  Upstream_Train.py                     # Self-supervised pretraining on the Finnish wrist–thigh data
  Capture24_train.py                    # Fine-tune + 5-fold CV on CAPTURE-24 (wrist)
  Sydney_train.py                       # Fine-tune + 5-fold CV on the Sydney study (wrist or thigh)
  Train_Capture24_Eval_Sydney_Wrist.py  # CAPTURE-24 model -> Sydney wrist data
  Train_Capture24_Eval_Sydney_Thigh.py  # CAPTURE-24 model -> Sydney thigh data
  Train_Sydney_Wrist_Eval_Capture24.py  # Sydney wrist model -> CAPTURE-24 data
  Train_Wrist_Eval_Thigh.py             # Sydney wrist model -> Sydney thigh data
  src/                                  # Datasets, models, config loader, resampling and utilities
params/
  models/upstream/config.yml            # Pretraining configuration
  models/downstream/*/config.yml        # Fine-tuning configurations
  normalization/                        # Per-dataset mean/std used to normalise inputs
results/                                # Window-level CV and transfer predictions (large CSVs gzipped)
report/
  DASH0047.qmd                          # Quarto report reproducing the confusion matrices
  DASH0047.html                         # Pre-rendered report
data/                                   # Put input data here (not distributed; see data/README.md)
```

## Installation

Python 3.11 or later is recommended. [actipy](https://github.com/OxWearables/actipy) needs a Java runtime (JDK 8 or later) to read raw device files.

```bash
git clone https://github.com/SydneyBioX/PASSomni.git
cd PASSomni/training
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is used automatically when available; otherwise the scripts fall back to the CPU (training on CPU is slow).

## Model weights

The four trained checkpoints (about 790 MB each) are too large for the Git repository and are distributed separately. See [`params/models/README.md`](params/models/README.md) for download links and SHA-256 checksums, and where to place each file.

## Data

| Dataset | Used for | Access |
|---|---|---|
| Finnish wrist–thigh cohort | Self-supervised pretraining | Not publicly available |
| CAPTURE-24 | Fine-tuning and evaluation (wrist) | Public, University of Oxford Research Archive |
| Sydney validation study | Fine-tuning and evaluation (wrist, thigh) | Not publicly available (participant privacy and ethics conditions) |

The scripts expect data under `data/` (see [`data/README.md`](data/README.md)). The normalisation parameters, configurations and all result files needed to reproduce the reported figures are included, so the report can be re-rendered without access to the restricted datasets.

## Reproducing the results

All scripts are run from the `code/` folder, and paths in the configurations are relative to it.

```bash
cd code

# 1. Preprocess the Finnish data and pretrain the encoder
python Finland_process.py --dir_a ../data/Finland/raw/wrist --dir_b ../data/Finland/raw/thigh \
    --name_a wrist --name_b thigh --out_dir ../data/Finland --make_windows
python Upstream_Train.py -p ../params/models/upstream/config.yml

# 2. Fine-tune with 5-fold cross-validation
python Capture24_train.py                                                  # CAPTURE-24 wrist
python Sydney_train.py -p ../params/models/downstream/Sydney/Wrist/config.yml
python Sydney_train.py -p ../params/models/downstream/Sydney/Thigh/config.yml

# 3. Cross-dataset and cross-placement transfer
python Train_Capture24_Eval_Sydney_Wrist.py
python Train_Capture24_Eval_Sydney_Thigh.py
python Train_Sydney_Wrist_Eval_Capture24.py
python Train_Wrist_Eval_Thigh.py
```

To rebuild the report from the shipped results:

```bash
cd report
quarto render DASH0047.qmd
```

Results are written as `.csv`; the copies shipped in `results/` are gzipped (`.csv.gz`) to keep the repository small, and pandas reads either form.

Experiment logging to [Weights & Biases](https://wandb.ai) is off by default (`WANDB: False`). To enable it, set `WANDB: True` in a config and log in with `wandb login`. Do not commit API keys to a config file.

## Summary of cross-validated performance

Per-class sensitivity (recall), 5-fold cross-validation grouped by participant:

| Classifier | Sensitivity |
|---|---|
| CAPTURE-24 wrist | sleep 96%, bicycling 89% |
| Sydney wrist | > 80% for sitting, standing, walking and cycling |
| Sydney thigh | about 95% for sitting and cycling, > 85% for standing and walking |

Full confusion matrices are in `report/DASH0047.html`.

## Citation

If you use this code or the models, please cite the PASSomni paper (see [`CITATION.cff`](../CITATION.cff)). Please also cite CAPTURE-24 (Chan et al., *Sci Data* 2024) and MonoSelfPAB (Logacjov & Bach, *Eng Appl Artif Intell* 2024).

## Licence

- Software: [PolyForm Noncommercial 1.0.0](../LICENSE)
- Documentation, results and example data: [CC BY-NC 4.0](../LICENSE-docs)

The software and models are free for academic, public-sector and other non-commercial use. Commercial use requires a separate licence; please contact the corresponding authors.

## Contact

- Jie Kang, Sydney Precision Data Science Centre, The University of Sydney
- Xiangnan Xu, Sydney Precision Data Science Centre, The University of Sydney
- Matthew Ahmadi, School of Psychological Sciences, Monash University

Please report bugs and ask questions through GitHub Issues.

## Acknowledgements

The model architecture builds on MonoSelfPAB (Logacjov & Bach, 2024). Preprocessing uses actipy from the OxWearables group. JK and XX are supported by the Jennie McKenzie Research Fund.
