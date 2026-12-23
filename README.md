# PadSpectra

PadSpectra reconstructs missing wavelength regions in leaf and soil spectra.
This release includes six validation-best exponential moving average (EMA)
checkpoints, training code, inference, and reconstruction tests for the two
flexible dense models with 50 nm bands.

| Model | Training variant | Predictor constraint | Checkpoints |
| --- | --- | --- | --- |
| A | `flexible_pure_dense_ffn` | Off | [20260804](weights/A_seed20260804.pth) · [20260805](weights/A_seed20260805.pth) · [20260806](weights/A_seed20260806.pth) |
| A-PC | `flexible_predictor_dense_ffn` | On | [20260804](weights/A-PC_seed20260804.pth) · [20260805](weights/A-PC_seed20260805.pth) · [20260806](weights/A-PC_seed20260806.pth) |

Both models use the same dense architecture and paired leaf energy penalty.
Each checkpoint supports two input modes. `full` uses all available supported
metadata. `no-num` retains the four categorical slots and masks the six
numerical properties. The predictor constraint is a training choice, independent
of the inference mode.

## Install and test

Use Python 3.10 or newer. The commands below use a Bash shell.

```bash
git clone https://github.com/ShenzhenCROPS/PadSpectra.git
cd PadSpectra
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the offline tests, install the development requirements. The tests load all
six checkpoints, check their hashes, reconstruct spectra, and train both variants
on a small synthetic dataset in temporary directories. They run on CPU without
the compiled research dataset.

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=1 python -m pytest -q
```

## Reconstruct spectra

```bash
python infer_padspectra.py \
  --checkpoint weights/A-PC_seed20260804.pth --mode full \
  --spectra input.h5 --metadata metadata.json --output completed.h5
```

The input HDF5 has a one-dimensional `wavelength` array and a two-dimensional
`spectra` array with one row per spectrum. Use a 1 nm grid from 350 to 2499
or 2500 nm. **Use -1 for missing wavelengths. Zero is a measured value.** Each
row must contain at least eight fully measured, grid-aligned 50 nm bands.
The model processes 350–2499 nm. If present and missing, the 2500 nm point is
extrapolated from the last five completed wavelengths. Supplied values are
preserved in the float32 output. Choose a new file for each run.

Provide a JSON list of metadata rows in the same order as the spectra. For
example, one leaf measurement can use the following row.

```json
[["Sample : Leaf", "Spectral type : Reflectance", "Spectrometer : ASD", "Measurement geometry : Hemispherical", "Leaf mass per area : 120 g/m2"]]
```

Use an empty list for a row with no metadata. See the [model guide](docs/padspectra_model.md)
for the supported fields and [checkpoint notes](weights/README.md) for the
selected epochs and verification instructions.

## Train

The [Gemini workbooks](Data/Gemini/) and [small example](Data/examples/) are
included. The complete multi-source dataset with the paper's predefined split
is required separately. Full training and the paper benchmark require the
[compiled files](Data/README.md), including the original paired leaf records.

```bash
export PADSPECTRA_DATA_DIR=/path/to/compiled-data
bash scripts/train_publication_model.sh A 20260804
bash scripts/train_publication_model.sh A-PC 20260804
```

Repeat with seeds `20260805` and `20260806` for the other runs. The launcher
uses `word_split_v2`, uniform masking, and the 10,000-epoch schedule. Each run
writes to `runs/<training_variant>_seed<seed>/`. Use `PADSPECTRA_RUNS_DIR` to
change the root or `PADSPECTRA_RUN_NAME` to name a separate run. To resume,
set `PADSPECTRA_RESUME_CHECKPOINT` to that run's local
`weights/training_checkpoint_180_latest.pth`. The published EMA exports are
for inference and evaluation.

## Evaluate reconstruction

Run one case or all six checkpoints with both input modes across all 20
publication windows. Each command prints one JSON record per checkpoint,
mode, and window. Use `--device cpu` to force CPU execution.

```bash
python evaluate_reconstruction.py --data "$PADSPECTRA_DATA_DIR" \
  --checkpoint weights/A-PC_seed20260804.pth --mode full --window 350-750
python evaluate_reconstruction.py --data "$PADSPECTRA_DATA_DIR" \
  --checkpoint weights/*.pth > scores.jsonl
```

The evaluator verifies the split against each checkpoint. It selects measured
test spectra, checks input coverage, and computes MAE, RMSE, and spectral angle
in degrees on withheld measurements only. For paper comparisons, average the
three seed-level scores for each model, input mode, and window. Hardware and
mixed precision can affect the final digits.

## License and data use

The [Apache License 2.0](LICENSE) covers source code. Source datasets retain
their original terms. See [Data](Data/README.md) for provenance and layout.
