# PadSpectra flexible dense models

A and A-PC share the same 50 nm dense architecture. A uses the spectral and
leaf energy objectives. A-PC also learns dataset-specific property predictors.
Both use the same split and three initialization seeds.

The [model](../padspecmodels_new.py), [trainer](../trainpadspecmodel_new.py),
[uniform masking policy](../trainpadspecmodel_uniform_mask.py),
[leaf energy loss](../leaf_energy.py), and [predictor selection](../property_gate.py)
implement training. [Inference](../infer_padspectra.py) and the
[reconstruction benchmark](../evaluate_reconstruction.py) load the same EMA weights.

## Input files

Run [inference](../README.md#reconstruct-spectra) with an HDF5 file containing
a one-dimensional `wavelength` array and a two-dimensional `spectra` array.
Use one row per spectrum and a 1 nm grid from 350 to 2499 or 2500 nm.
Mark missing wavelengths with `-1`. Supply at least eight complete 50 nm
bands aligned to the grid starting at 350 nm. Measured zeros are valid.

The metadata JSON file contains one list per spectrum in the same order.
For example, this single row describes a leaf reflectance measurement.

```json
[["Sample : Leaf", "Spectral type : Reflectance", "Spectrometer : ASD", "Measurement geometry : Hemispherical", "Leaf mass per area : 120 g/m2"]]
```

Use `--mode no-num` for categorical inputs or `--mode full` to include available
numerical properties. Both modes use the same weights. Choose a new output
path. The output HDF5 preserves the wavelength grid and measured values in
float32.

## Input and output contract

| Item | Shape | Meaning |
| --- | --- | --- |
| Spectrum input | `(B, 43, 50)` | 43 contiguous bands containing 50 wavelengths each |
| Context input | `(B, 10, 6)` | Ten fixed metadata/property slots with up to six tokens per slot |
| Raw prediction | `(B, 43, 50)` | Predicted values at all 2,150 modeled wavelengths |
| Missing-band mask | `(B, 43, 1)` | `True` when any input value in a band is negative |
| Completed spectrum | `(B, 43, 50)` | Predictions merged with observed input by `AutoEncoder.pad()` |

The data loader reads 2,151 spectral values. The measured or fitted 2500 nm
value is kept separately, while 350–2499 nm is reshaped into `43 × 50` for the
model.

## Dense architecture

```mermaid
flowchart LR
    S["Masked spectrum<br/>(B, 43, 50)"] --> PI["Linear projection<br/>50 → 180"]
    PI --> SP["Learned band-position embedding"]

    P["Context tokens<br/>(B, 10, 6)"] --> WE["Token/numeric embedding<br/>→ 180"]
    WE --> WP["Word-position encoding"]
    WP --> PQ["Learned-query attention<br/>+ dense GELU FFN"]

    SP --> F0
    PQ --> F0["Five spectrum-query fusion blocks<br/>10-head attention + dense GELU FFN"]
    F0 --> OF["Output fusion block<br/>180 → 50"]
    PQ --> OF
    OF --> CS["1-D convolutional smoothing"]
    CS --> R["Raw reconstructed spectrum<br/>(B, 43, 50)"]
```

Each 50-value spectral band is projected to the hidden width of 180 and receives
a learned band-position embedding. Missing bands stay in the attention sequence
so they can query observed wavelengths and context.

The context encoder embeds categorical tokens and standardized numerical
values. A learned query pools the tokens in each context slot. Its transformer
layer and all six spectrum-fusion layers use a two-layer dense GELU
feed-forward network. The hidden width is 180.

At each of the first five fusion blocks, the current spectrum tokens are the
queries. Current spectrum tokens plus the static context embeddings provide
keys and values. Padded context entries are masked. The final fusion block maps
each 180-dimensional spectrum token back to 50 values. Two one-dimensional
convolutions smooth the flattened output.

```text
1 channel → 45 channels, kernel 7 → GELU → 1 channel, kernel 5
```

## Runtime context

The `word_split_v2` encoding uses ten fixed slots.

1. Sample type
2. Spectral type
3. Spectrometer
4. Measurement geometry
5. Soil pH measured in water
6. Soil pH measured in CaCl₂ solution
7. Generic soil pH
8. Leaf water content in `g/m²`
9. Leaf mass per area in `g/m²`
10. Soil gravimetric water content in `%`

The vocabulary and numerical normalization statistics are learned only from
the predefined optimization rows and are saved in the checkpoints. Missing,
inapplicable, or unseen context values are represented by the padding index.
There is no unknown token.

During training, sample and spectral type are always retained. Spectrometer and
measurement geometry are independently dropped with probability 0.5. Each
available numerical context property is independently retained with probability
0.5. Validation and inference use the available context without stochastic
dropout.

## Publication masking policy

The same artificial masking distribution is used throughout training.

- Alternate the primary missing edge between the low- and high-wavelength end.
- Mask 1–29 complete 50 nm bands at that edge.
- With probability 0.5, mask 1–12 bands at the opposite edge.
- Every fifth batch, also mask one contiguous 1–12-band block, clipped at the grid edge.
- Apply the sampled pattern to the complete batch.
- Retain samples with at least eight complete observed bands.

Up to 16 attempts are made to obtain a usable augmented batch with more missing
values than the original input.

## Training objectives

Missing points are encoded as `-1` and clamped to zero before projection.
Measured zeros remain valid targets. The spectral loss combines MAE at measured
points in masked bands, twice the mean squared first difference near masked
regions, and the mean negative-value penalty.

Both variants use 6,264 train-only pairs of hemispherical leaf reflectance and
transmittance. The training code checks the pair count and manifest digest.
At wavelengths missing from at least one usable partner, observed values and
predictions are combined. The extra loss is `0.1 × mean(max(R + T − 1, 0)²)`.

A-PC trains independent linear heads on standardized raw predictions over
350–2499 nm. Head identity includes dataset, property, note and unit. A property
given as context is excluded from the corresponding supervision.

| Epochs | A-PC predictor behavior |
| --- | --- |
| 1–4999 | Inactive |
| 5000–5999 | Fit heads on detached predictions so predictor gradients cannot alter reconstruction |
| 6000–6499 | Train jointly with a property loss weight of 0.0005 |
| 6500–10000 | Continue joint training with the retained heads |

The trainer records five-mask scores before epochs 6000 and 6500. Only the
second assessment prunes heads. Each candidate needs at least 20 distinct
training specimens and mean R² of at least 0.5 across the five masks. Scans
are aggregated by specimen and the corresponding property is withheld from
context during scoring.

## Training and evaluation

Set `PADSPECTRA_DATA_DIR` to the [compiled dataset](../Data/README.md#compiled-training-dataset-layout).
Run the following commands from the repository root.

```bash
export PADSPECTRA_DATA_DIR=/path/to/compiled-data
bash scripts/train_publication_model.sh A 20260804
bash scripts/train_publication_model.sh A-PC 20260804
```

Repeat with `20260805` and `20260806` for the other seeds. Local runs are saved
under `runs/<training_variant>_seed<seed>/`. Use `PADSPECTRA_RUNS_DIR` to change
the root or `PADSPECTRA_RUN_NAME` to name a separate run.

To evaluate one model on one window, or all six models across both input
modes and all 20 windows, use the corresponding command below.

```bash
python evaluate_reconstruction.py --data "$PADSPECTRA_DATA_DIR" \
  --checkpoint weights/A-PC_seed20260805.pth --mode no-num --window 350-750
python evaluate_reconstruction.py --data "$PADSPECTRA_DATA_DIR" \
  --checkpoint weights/*.pth > scores.jsonl
```

The evaluator checks the split against each model and writes one JSON record
per model, seed, input mode and window. Average each metric over the three
seeds for a given model, mode and window to compare with the paper.

## Training configuration

| Setting | Publication value |
| --- | --- |
| Models | A and A-PC |
| Context encoding | `word_split_v2` |
| Optimizer | Adam |
| Initial learning rate | `3e-4` |
| Batch size | `3500` |
| Hidden width | `180` |
| Training end | Epoch `10,000` |
| Warmup | `500` successful optimizer steps |
| Schedule | Hold through epoch 2,000, then cosine decay to `3e-5` at 9,000 and `1e-5` at 10,000 |
| Gradient clipping | Norm `1.0` |
| Mixed precision | Enabled on CUDA |
| EMA decay | `0.99` |
| EMA update | Every five successful optimizer steps |
| Validation interval | Every ten epochs |
| Default seed | `20260804` |

The predefined train, validation, and test indices are used verbatim. The
trainer checks partition sizes, bounds, uniqueness, disjointness, and complete
row coverage. Validation rows never receive gradient updates, and test rows are
not used during training or checkpoint selection.

The primary checkpoint criterion is EMA withheld-wavelength MAE. Full-state
checkpoints contain the model, EMA model, optimizer, scheduler, gradient scaler,
random-generator states, split metadata, context vocabulary, normalization
statistics, and loss history. Set `PADSPECTRA_RESUME_CHECKPOINT` to resume a
matching local training run.

## Data compatibility

The trainer expects these external artifacts below `Data/` or the directory
selected by `PADSPECTRA_DATA_DIR`.

| Artifact | Relevant content |
| --- | --- |
| `spectra.h5` | Aligned 350–2500 nm spectra |
| `metadata.json` | Row-aligned context and property measurements |
| `split_indices.json` | Predefined train/validation/test indices and audits |
| `processing_manifest.json` | Frozen preprocessing profile and retained-property invariant |
| `target_schema.json` | Canonical property and unit definitions |

## Reconstruction benchmark

The model uses 2,150 wavelengths from 350 to 2499 nm. After a 15-point moving
average around band boundaries, the implementation copies back every supplied
measurement. A missing 2500 nm value is extrapolated with the weights
`[-0.4, -0.1, 0.2, 0.5, 0.8]` on 2495–2499 nm and clipped at zero.

The independent split has 18,654 rows. Excluding MARMIT, PROSPECT and PROSPECT_T
leaves 17,454 measured spectra. The 20 windows have inclusive endpoints.
LUCAS_2009 and LUCAS_2015 use only 450–2499 nm. Eligible spectra cover every
requested model input and retain at least eight complete 50 nm bands.
The 2500 nm point is never a model input. It is scored only when measured
and outside the requested window.

MAE and RMSE pool withheld measured wavelengths. Masked spectral angle is
computed per spectrum with at least two valid targets and nonzero reference
and prediction norms. The evaluator reports mean, median and 90th percentile
in degrees. Naturally missing wavelengths have no ground truth and are excluded.
