"""Evaluate the publication checkpoints on measured spectra in the test split."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

import trainpadspecmodel_new as training
from infer_padspectra import complete_batch, encode_context, model_from_checkpoint


WINDOWS = (
    (350, 1050),
    (350, 750),
    (500, 1100),
    (900, 1450),
    (950, 1700),
    (1700, 2500),
    (1400, 2500),
    (700, 1300),
    (1300, 1900),
    (1500, 2100),
    (1900, 2500),
    (2000, 2450),
    (350, 950, 1450, 1900),
    (350, 950, 1900, 2450),
    (400, 750, 1700, 2500),
    (700, 1300, 1700, 2300),
    (900, 1350, 1900, 2450),
    (500, 1700),
    (1000, 1500),
    (1700, 2300),
)


def label(w):
    return "+".join(f"{a}-{b}" for a, b in zip(w[::2], w[1::2]))


LABELS = tuple(map(label, WINDOWS))


def eligible(good, obs, lucas):
    """Require the requested coverage (LUCAS clipped) AND eight complete observed bins."""
    requested = np.zeros(2150, dtype=bool)
    requested[obs] = True
    minimum = training.minimum_observed_bands
    result = np.zeros(len(good), dtype=bool)
    for group in (False, True):
        rows = np.flatnonzero(lucas == group)
        mask = requested.copy()
        if group:
            mask[:100] = False
        # All remaining requested wavelengths must be measured on each row.
        # Thus, for rows passing coverage, fully measured bins are precisely
        # the fully requested bins, even for discontiguous windows.
        if mask.reshape(43, 50).all(1).sum() >= minimum:
            result[rows] = good[np.ix_(rows, np.flatnonzero(mask))].all(1)
    return result


def padding_metrics(
    reference: np.ndarray,
    estimate: np.ndarray,
    target_mask: np.ndarray,
    batch_size: int,
) -> dict[str, float | int | None]:
    absolute_sum = 0.0
    squared_sum = 0.0
    target_count = 0
    angles = []
    if estimate.shape != reference.shape:
        raise ValueError(
            f"Estimate/reference shape mismatch: {estimate.shape} != {reference.shape}"
        )
    for start in range(0, len(reference), batch_size):
        stop = min(start + batch_size, len(reference))
        real = reference[start:stop].astype(np.float64, copy=False)
        predicted = estimate[start:stop].astype(np.float64, copy=False)
        mask = target_mask[start:stop]
        error = predicted - real
        absolute_sum += float(np.abs(error[mask]).sum(dtype=np.float64))
        squared_sum += float(np.square(error[mask]).sum(dtype=np.float64))
        target_count += int(mask.sum())

        masked_real = np.where(mask, real, 0.0)
        masked_predicted = np.where(mask, predicted, 0.0)
        dot = np.sum(masked_real * masked_predicted, axis=1, dtype=np.float64)
        real_norm = np.sqrt(np.sum(np.square(masked_real), axis=1, dtype=np.float64))
        predicted_norm = np.sqrt(
            np.sum(np.square(masked_predicted), axis=1, dtype=np.float64)
        )
        denominator = real_norm * predicted_norm
        valid = (mask.sum(axis=1) >= 2) & np.isfinite(denominator) & (denominator > 0)
        cosine = np.clip(dot[valid] / denominator[valid], -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cosine)))

    if target_count == 0:
        raise ValueError("No withheld measured target values were available")
    angle_values = np.concatenate(angles)

    return {
        "target_values": target_count,
        "mae": absolute_sum / target_count,
        "rmse": float(np.sqrt(squared_sum / target_count)),
        "masked_sam_valid_rows": int(len(angle_values)),
        "masked_sam_mean_deg": float(np.mean(angle_values, dtype=np.float64))
        if len(angle_values)
        else None,
        "masked_sam_median_deg": float(np.median(angle_values))
        if len(angle_values)
        else None,
        "masked_sam_p90_deg": float(np.percentile(angle_values, 90))
        if len(angle_values)
        else None,
    }


def load_test_data(data):
    """Validate the indexed split and read only measured test rows in source order."""
    split_path = data / "split_indices.json"
    with (data / "metadata.json").open(encoding="utf-8") as f:
        metadata = json.load(f)
    _, _, split = training.load_predefined_split(metadata, split_path, len(metadata))
    with split_path.open(encoding="utf-8") as f:
        indices = np.sort(json.load(f)["partitions"]["test"]["indices"])
    names = np.array([training._dataset_label(metadata[i]) for i in indices])
    measured = ~np.isin(names, ["MARMIT", "PROSPECT", "PROSPECT_T"])
    indices = indices[measured]
    lucas = np.isin(names[measured], ["LUCAS_2009", "LUCAS_2015"])
    with h5py.File(data / "spectra.h5", "r") as source:
        spectra = source["spectra"]
        if spectra.shape != (len(metadata), 2151) or not np.array_equal(
            source["wavelength"][:], np.arange(350, 2501)
        ):
            raise ValueError("Expected aligned 350–2500 nm spectra on a 1 nm grid")
        # Read each compressed HDF5 chunk at most once.
        size = spectra.chunks[0] if spectra.chunks else 512
        raw = np.empty((len(indices), 2151), dtype=np.float32)
        for chunk in np.unique(indices // size):
            start = chunk * size
            lo, hi = np.searchsorted(indices, [start, start + size])
            raw[lo:hi] = spectra[start : start + size][indices[lo:hi] - start]
    raw[lucas, :100] = -1
    raw[lucas, -1] = -1
    return raw, [metadata[i] for i in indices], lucas, split["split_index_sha256"]


def window_masks(raw, lucas, window):
    """Use inclusive endpoints. The model never sees the 2500 nm value."""
    requested = np.zeros(2151, dtype=bool)
    for start, end in zip(window[::2], window[1::2]):
        requested[start - 350 : end - 349] = True
    observed = np.flatnonzero(requested[:-1])
    good = np.isfinite(raw) & (raw >= 0)
    good[lucas, :100] = False
    good[lucas, -1] = False
    rows = np.flatnonzero(eligible(good, observed, lucas))
    targets = good[rows] & ~requested
    return rows, observed, targets


def evaluate_window(model, encoded, raw, lucas, window, batch_size, device):
    rows, observed, targets = window_masks(raw, lucas, window)
    prediction = np.empty((len(rows), 2151), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        ids = rows[start : start + batch_size]
        partial = np.full((len(ids), 2151), -1, dtype=np.float32)
        partial[:, observed] = raw[np.ix_(ids, observed)]
        partial[lucas[ids], :100] = -1
        prediction[start : start + len(ids)] = complete_batch(
            model, partial, encoded[ids], device
        )
    return dict(
        window=label(window),
        eligible_rows=len(rows),
        tested_rows=int(targets.any(1).sum()),
        **padding_metrics(raw[rows], prediction, targets, batch_size),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=training.DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--window", choices=LABELS, help="Default is all 20 windows")
    parser.add_argument("--mode", choices=["no-num", "full"], help="Default is both")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default=training.device.type
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = torch.device(args.device)
    windows = WINDOWS if args.window is None else [WINDOWS[LABELS.index(args.window)]]
    raw, metadata, lucas, split_hash = load_test_data(args.data)
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["split"]["split_index_sha256"] != split_hash:
            raise ValueError(f"Test split differs from the training split for {path}")
        if (
            checkpoint["checkpoint_type"] != "best_validation"
            or checkpoint["validation_weights"] != "ema"
        ):
            raise ValueError("Use a validation-best EMA checkpoint for evaluation")
        model, context = model_from_checkpoint(checkpoint, None, device)
        for mode in [args.mode] if args.mode else ["no-num", "full"]:
            encoded = encode_context(metadata, context, mode)
            for window in windows:
                scores = evaluate_window(
                    model, encoded, raw, lucas, window, args.batch_size, device
                )
                print(
                    json.dumps(
                        dict(
                            variant=checkpoint["training_variant"],
                            seed=checkpoint["training_seed"],
                            epoch=checkpoint["epoch"],
                            mode=mode,
                            **scores,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
