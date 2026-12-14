# Data

Input data are not distributed with this repository. The scripts expect this layout (paths are relative to `code/`, from which the scripts are run):

```
data/
  capture24/                     # CAPTURE-24, downloaded from the Oxford Research Archive
    P001.csv.gz ... P151.csv.gz
    annotation-label-dictionary.csv
  cache/capture24/               # Created automatically: cached windows (X.npy, Y.npy, T.npy, pid.npy)
  Sydney/                        # Sydney validation study (restricted access)
    Wrist Left labelled/
    Thigh labelled/
  Finland/                       # Finnish wrist–thigh cohort (restricted access)
    Windows/                     # Output of code/Finland_process.py --make_windows
```

- **CAPTURE-24:** Chan S, Hang Y, Tong C, et al. CAPTURE-24: a large dataset of wrist-worn activity tracker data collected in the wild for human activity recognition. *Sci Data* 2024;11:1135. Download from the University of Oxford Research Archive.
- **Sydney validation study:** Ahmadi MN, Koemel N, Biswas R, et al. *Int J Behav Nutr Phys Act* 2026;23:68. These data are not publicly available because of participant privacy and ethics conditions (Sydney Local Health District ETH02815, ETH00138). Contact the corresponding authors about access.
- **Finnish cohort:** used only for self-supervised pretraining. These data are not publicly available.

Nothing in this folder except this README should be committed (see `.gitignore`).
