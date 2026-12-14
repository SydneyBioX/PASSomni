# PASSomni

**PASSomni** is an end-to-end platform for wearable accelerometer analytics and interactive health dashboards. It analyses raw wrist or thigh accelerometer files on the researcher's own computer, classifies each 10-second window into everyday behaviours (sleep, sitting, standing, walking, stair climbing, running and cycling) with self-supervised deep-learning models, estimates energy expenditure and steps, and presents the results in an interactive dashboard with analysis-ready tables. No programming is needed, and participant data stay on the local machine.

> Kang J\*, Xu X\*, Torkel M, Willie E, Acquah A, Koemel N, Yang J, Stamatakis E, Ahmadi M\*. *PASSomni: An End-to-End Platform for Wearable Accelerometer Analytics and Interactive Health Dashboards.* (manuscript in preparation)
>
> \*Corresponding authors

## Get PASSomni

This repository contains the **open edition** of PASSomni: the complete desktop application, with wrist and thigh activity recognition, energy expenditure, wrist step count and thigh cadence, free for non-commercial use. See [`app/README.md`](app/README.md) to install and run it.

A **full edition**, which adds a thigh sleep model, is available to research collaborators under a licence agreement; please contact the corresponding authors.

## Repository contents

| Folder | Contents |
|---|---|
| [`app/`](app) | The PASSomni desktop application (open edition): local FastAPI server, Gradio dashboard, preprocessing and analysis pipeline. Model files are downloaded from the GitHub Release with `app/download_models.py`. |
| [`training/`](training) | Code, configurations, normalisation parameters and cross-validation results for pretraining and fine-tuning the activity-recognition models. Training checkpoints are attached to the GitHub Release; see [`training/params/models/README.md`](training/params/models/README.md). |

## Citation

If you use PASSomni, please cite the paper above (see [`CITATION.cff`](CITATION.cff)).

## Licence

- Software: [PolyForm Noncommercial 1.0.0](LICENSE)
- Documentation, results and example data: [CC BY-NC 4.0](LICENSE-docs)
- Bundled third-party code keeps its own licence: the wrist step-count code and model and the `.gt3x` decoder are covered by the University of Oxford Academic Use Licence (see `app/README.md`).

PASSomni is free for academic, public-sector and other non-commercial use. Commercial use requires a separate licence; please contact the corresponding authors.

## Contact

- Jie Kang, Sydney Precision Data Science Centre, The University of Sydney
- Xiangnan Xu, Sydney Precision Data Science Centre, The University of Sydney
- Matthew Ahmadi, School of Psychological Sciences, Monash University

Please report bugs and ask questions through GitHub Issues.
