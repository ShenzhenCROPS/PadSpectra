# PadSpectra

PadSpectra reconstructs leaf reflectance, leaf transmittance, and soil reflectance
from partial measurements across **350–2500 nm**.

This repository provides two flexible dense models with 50 nm bands. **A** uses
auxiliary inputs. **A-PC** adds a property prediction constraint during training.
[Final weights](weights/) are available for three seeds per model.

## Reconstruct spectra

Use Python 3.10 or later. From the repository root, run

```bash
python -m pip install -r requirements.txt
python infer_padspectra.py --checkpoint weights/A-PC_seed20260805.pth \
  --spectra input.h5 --metadata metadata.json --mode no-num --output completed.h5
```

Use `-1` for missing values and keep measured zeros. Each spectrum needs at least
eight complete 50 nm bands. `no-num` uses categorical metadata. `full` also uses
available numerical properties. See the [input format](docs/padspectra_model.md#input-files).

## Train and test

[Training and evaluation](docs/padspectra_model.md#training-and-evaluation) require
the separate compiled dataset. [Gemini spectra](Data/Gemini/) are included.
The following tests run without the compiled dataset.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

[Model guide](docs/padspectra_model.md) · [Data and usage terms](Data/README.md) · [Code license](LICENSE)
