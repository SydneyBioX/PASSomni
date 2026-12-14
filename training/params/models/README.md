# Model weights

The trained checkpoints are not stored in Git because of their size. Download them from the release below and place each file at the path shown. The configuration files in this folder are tracked in Git.

**Download:** the assets of the latest [GitHub Release](https://github.com/SydneyBioX/PASSomni/releases/latest).

| File | Place at | Size (bytes) | SHA-256 |
|---|---|---|---|
| `upstream.ckpt` | `params/models/upstream/upstream.ckpt` | 790,549,977 | `abc03b0f251ad0ff9a87f8f3914ffc66116cccdf0a73e1661829cafeece0f762` |
| `Capture24_Wrist.ckpt` | `params/models/downstream/Capture24/Capture24_Wrist.ckpt` | 793,782,593 | `beac3c900b64bd29b54b0bc9a6715a9910e2d091601035a8ecbac8782ead0e9d` |
| `Sydney_Wrist.ckpt` | `params/models/downstream/Sydney/Wrist/Sydney_Wrist.ckpt` | 793,788,353 | `d4ad0cb1f263890f2e78ad3d7f62e336f8e9763768812090ef11fabd9906f676` |
| `Sydney_Thigh.ckpt` | `params/models/downstream/Sydney/Thigh/Sydney_Thigh.ckpt` | 793,788,289 | `98616c21dca570be849e361b7e8ea8f46f5fcaf8f6ff2ace0919d2c7eab11e4b` |

Check a download with:

```bash
sha256sum params/models/upstream/upstream.ckpt          # Linux
shasum -a 256 params/models/upstream/upstream.ckpt      # macOS
```

The weights are released under the same non-commercial terms as the software (see `../../../LICENSE`).
