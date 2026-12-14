# Wrist step count

Wrist step counting in PASSomni adapts the [stepcount](https://github.com/OxWearables/stepcount) package and its self-supervised step-detection model, developed by the OxWearables group at the University of Oxford (Small et al., *Med Sci Sports Exerc* 2024).

**Copyright © 2023, University of Oxford.** This code, the model file `params/models/stepcount/wrapped_ssl_model.joblib.lzma`, and the offline copy of [ssl-wearables](https://github.com/OxWearables/ssl-wearables) in `torch_hub_cache/` are covered by the University of Oxford Academic Use Licence (see `LICENSE.md` here and `torch_hub_cache/OxWearables_ssl-wearables_v1.0.0/LICENSE.md`). They may be used for academic, non-commercial research only, under those terms.

`../sensor_extensions.py` calls `wrapper.process()` and aligns the steps to PASSomni's 10-second windows.

Changes from the upstream package: imports are package-relative, `wrapper.process()` can return the step predictions directly without writing intermediate files, and `torch_hub_cache/` keeps only the files that `torch.hub` needs to load the model offline.
