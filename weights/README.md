# 50 nm flexible dense checkpoints

Each file contains the validation-best EMA reconstruction model for one run.
The selection criterion was withheld-wavelength validation MAE. The A-PC
exports also contain the EMA linear heads, their enabled mask, target
definitions, and training means and standard deviations.

| Model | Seed | Selected epoch | Enabled predictor heads | File |
| --- | --- | --- | --- | --- |
| A | 20260804 | 10000 | — | [A_seed20260804.pth](A_seed20260804.pth) |
| A | 20260805 | 9870 | — | [A_seed20260805.pth](A_seed20260805.pth) |
| A | 20260806 | 9910 | — | [A_seed20260806.pth](A_seed20260806.pth) |
| A-PC | 20260804 | 10000 | 160 | [A-PC_seed20260804.pth](A-PC_seed20260804.pth) |
| A-PC | 20260805 | 9990 | 162 | [A-PC_seed20260805.pth](A-PC_seed20260805.pth) |
| A-PC | 20260806 | 9950 | 163 | [A-PC_seed20260806.pth](A-PC_seed20260806.pth) |

Verify the [SHA-256 manifest](SHA256SUMS) from the repository root.

```bash
(cd weights && sha256sum -c SHA256SUMS)
```

Load with `torch.load(path, map_location="cpu", weights_only=True)` or use
[the inference CLI](../infer_padspectra.py). The `ema_model_state_dict` and
`context` entries contain the weights, vocabulary, and normalization data
needed for reconstruction. A-PC's `ema_property_predictor_state_dict` operates
on the standard-normal-variate transform of the raw 2,150-wavelength prediction.
The heads constrain training and are unnecessary for spectral completion.

These exports omit optimizer, scheduler, random-generator states and run logs.
Use a full training checkpoint created locally to resume optimization.
