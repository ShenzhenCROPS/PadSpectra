# Data

This directory contains the complete de-identified Gemini spectra export, a
small example, and the layout of the external PadSpectra training dataset.

## Complete Gemini spectra

[`Gemini/`](Gemini/) includes all 772 rows from the Gemini source workbook,
split into reflectance and transmittance workbooks. Both retain all 2,151
wavelengths from 350 to 2500 nm. There are 771 populated spectra and one blank
spectrum row. Original spectral values and source order within each spectral
type are preserved. The accompanying
[`Gemini/README.md`](Gemini/README.md) records the species counts, source
checksum, retained fields, and source measurement details.

## Included Gemini example

`examples/gemini_leaf_spectra_sample.xlsx` contains eight measured leaf
spectra: one reflectance and one transmittance record for each of four species
represented in the source workbook. The spectra span 350–2500 nm at 1 nm
intervals.

The workbook has two sheets:

- `README`: provenance, selection method, source checksum, and use limits
- `Spectra`: synthetic sample IDs, species, spectral type, and spectral values

Original dates, plot numbers, sample IDs, notes, and instrument IDs were
removed. This example is provided for input inspection and demos; it is not
the complete training dataset and does not reproduce the predefined data
partitions. The source checksum recorded in the workbook allows the extraction
to be traced to the maintainers' `GEMINIall.xlsx` source file.

The repository's Apache License 2.0 covers source code. Data reuse remains
subject to the terms of the original Gemini dataset.

## Compiled training dataset layout

PadSpectra does not redistribute the compiled training dataset. Supply the
following files in this directory, or set `PADSPECTRA_DATA_DIR` to an equivalent
external directory:

| File | Description |
| --- | --- |
| `spectra.h5` | Aligned spectra with wavelengths from 350 to 2500 nm and any required masks |
| `metadata.json` | Row-aligned sample metadata and property measurements |
| `target_schema.json` | Canonical property, unit, note, and dataset target definitions |
| `split_indices.json` | Predefined train, validation, and independent test indices plus audits |
| `processing_manifest.json` | Frozen preprocessing profile and retained-property audit |
| `SHA256SUMS` | Checksums for immutable dataset artifacts |

Training verifies alignment, partition integrity, target definitions, and
checksums before optimization. Do not add restricted source datasets to this
repository.
