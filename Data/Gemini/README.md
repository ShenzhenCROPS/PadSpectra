# Gemini leaf spectra

The following workbooks contain every spectrum row from `GEMINIall.xlsx`,
grouped by spectral type and retaining source order within each file.

- [`gemini_leaf_reflectance.xlsx`](gemini_leaf_reflectance.xlsx) contains all
  386 reflectance rows.
- [`gemini_leaf_transmittance.xlsx`](gemini_leaf_transmittance.xlsx) contains
  all 386 transmittance rows.

Together, the files have 772 rows, including 771 populated spectra and one
entirely blank spectrum row. Each row has 2,151 wavelength columns from 350
to 2500 nm at 1 nm intervals.

## Workbook layout

Each `Spectra` worksheet has three identifying columns followed by the
wavelength columns.

- `Spectrum ID` is a synthetic row identifier from `GEMINI_000001` through
  `GEMINI_000772`.
- `Species` retains the source species label.
- `Spectral type` expands source `R` and `T` labels to `Reflectance` and
  `Transmittance`.
- Numeric column headers are wavelengths in nm. Their cells preserve the
  original spectral values and blanks.

Each `README` worksheet records the source checksum and export details.
Dates, traits, plot numbers, notes, and original sample and instrument
identifiers are omitted from this spectra-only export.

## Source row counts

| Species | Reflectance rows | Transmittance rows |
| --- | --- | --- |
| Bean | 64 | 64 |
| Common_bean | 91 | 91 |
| Cowpea | 141 | 141 |
| Sorghum | 90 | 90 |
| Total | 386 | 386 |

Counts include the blank source spectrum row, `GEMINI_000094`. All 2,563
negative source values are preserved. Underlying spectral values match the
source exactly. The cells display six decimals and retain the full source
precision.

## Provenance and reuse

The source workbook SHA-256 is
`c4731b6372a68180c7977c0b154459ebbde121998c6171c6d3fe90591d929ffc`.

Data reuse is subject to the terms of the original Gemini dataset. The
repository's Apache License 2.0 applies to source code.
