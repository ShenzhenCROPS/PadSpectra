#!/usr/bin/env python3
"""Train the published dense PadSpectra model with one mask policy for all epochs.

Both flexible variants use the same spectral augmentation sampler.

* one large edge mask of 1--29 complete 50 nm bands
* a short mask of 1--12 bands at the opposite edge with 50% probability
* one additional contiguous mask of 1--12 bands (50--600 nm) every fifth
  batch.

The same distribution is used from the first through the last epoch.
"""

import torch


bandnum = 43
bandwidth = 50
minimum_observed_bands = 8
maximum_missing_bands = bandnum - minimum_observed_bands
LARGE_BAND_LIMIT = 30  # torch.randint upper bound: 1--29 bands
OPPOSITE_EDGE_PROBABILITY = 0.5
OPPOSITE_EDGE_MIN_BANDS = 1
OPPOSITE_EDGE_MAX_BANDS = 12
EXTRA_BLOCK_INTERVAL = 5
EXTRA_BLOCK_MIN_BANDS = 1
EXTRA_BLOCK_MAX_BANDS = 12


def usable_spectrum_mask(spectra):
    """Return rows with at least eight fully observed 50 nm bands."""
    if spectra.ndim != 3 or spectra.shape[1:] != (bandnum, bandwidth):
        raise ValueError(f"Spectra must have shape (batch, {bandnum}, {bandwidth})")
    missing_bands = (spectra < 0).any(dim=-1).sum(dim=-1)
    return missing_bands <= maximum_missing_bands


def sample_extra_block(generator=None):
    """Sample an extra block spanning one to twelve complete 50 nm bands."""
    block_start = int(
        torch.randint(
            0,
            bandnum - 3,
            (),
            generator=generator,
        ).item()
    )
    block_bands = int(
        torch.randint(
            EXTRA_BLOCK_MIN_BANDS,
            EXTRA_BLOCK_MAX_BANDS + 1,
            (),
            generator=generator,
        ).item()
    )
    block_end = min(bandnum, block_start + block_bands)
    return block_start, block_end


def build_uniform_mask_batch(
    spectra_batch,
    epoch,
    batch_index,
    generator=None,
):
    """Apply the epoch-independent three-region augmentation policy."""
    del epoch
    original_missing = (spectra_batch < 0).sum()
    usable = torch.ones(
        spectra_batch.size(0),
        dtype=torch.bool,
        device=spectra_batch.device,
    )
    spectra_batch_input = spectra_batch

    for _ in range(16):
        spectra_batch_input = spectra_batch.clone()
        large_bands = int(
            torch.randint(
                1,
                LARGE_BAND_LIMIT,
                (),
                generator=generator,
            ).item()
        )
        mask_opposite_edge = bool(
            torch.rand((), generator=generator).item() < OPPOSITE_EDGE_PROBABILITY
        )

        if batch_index % 2 == 0:
            spectra_batch_input[:, :large_bands, :] = -1
            if mask_opposite_edge:
                short_bands = int(
                    torch.randint(
                        OPPOSITE_EDGE_MIN_BANDS,
                        OPPOSITE_EDGE_MAX_BANDS + 1,
                        (),
                        generator=generator,
                    ).item()
                )
                spectra_batch_input[:, -short_bands:, :] = -1
        else:
            spectra_batch_input[:, -large_bands:, :] = -1
            if mask_opposite_edge:
                short_bands = int(
                    torch.randint(
                        OPPOSITE_EDGE_MIN_BANDS,
                        OPPOSITE_EDGE_MAX_BANDS + 1,
                        (),
                        generator=generator,
                    ).item()
                )
                spectra_batch_input[:, :short_bands, :] = -1

        if batch_index % EXTRA_BLOCK_INTERVAL == 0:
            block_start, block_end = sample_extra_block(generator)
            spectra_batch_input[:, block_start:block_end, :] = -1

        missing_input = spectra_batch_input < 0
        usable = usable_spectrum_mask(spectra_batch_input)
        masked_missing = missing_input.sum()
        if usable.any() and masked_missing > original_missing:
            break

    return spectra_batch_input, usable


if __name__ == "__main__":
    from trainpadspecmodel_new import main

    main()
