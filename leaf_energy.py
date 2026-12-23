"""Training-only, paired directional-hemispherical leaf energy constraint."""

from collections import defaultdict
import hashlib
import json

import numpy as np
import torch

WEIGHT = 0.1
EXPECTED_PAIRS = 6264
EXPECTED_SHA = "71a197b11af93df28b0ad0267bb291f35e07f0d05ec334db735842fe0a45f55c"


def manifest(metadata, indices):
    groups = defaultdict(lambda: defaultdict(list))
    for i in indices:
        d = dict(s.split(" : ", 1) for s in metadata[i] if " : " in s)
        if (
            d.get("Sample") != "Leaf"
            or d.get("Measurement geometry") != "Hemispherical"
            or not d.get("Sample ID")
        ):
            continue
        groups[d["Sample ID"]][d.get("Spectral type")].append((int(i), d["Dataset"]))
    out = []
    for sid, by_type in sorted(groups.items()):
        r, t = by_type["Reflectance"], by_type["Transmittance"]
        if len(r) == len(t) == 1:
            out.append(
                dict(
                    sample_id=sid,
                    reflectance_row=r[0][0],
                    transmittance_row=t[0][0],
                    reflectance_dataset=r[0][1],
                    transmittance_dataset=t[0][1],
                )
            )
    return out


def digest(records):
    return hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def penalty(x, prediction, usable):
    """Shapes (pair, R/T, band, nm), except usable (pair, R/T). Input is AFTER masking."""
    x = x.detach().float()
    missing = x < 0
    composite = torch.where(missing, prediction.float(), x)
    active = missing.any(1) & usable.all(1)[:, None, None]
    excess = (composite.sum(1) - 1).clamp_min(0)
    pts = active.sum()
    numerator = excess.square().masked_fill(~active, 0).sum()
    return numerator / pts.clamp_min(1), torch.stack(
        (pts, (active & (excess > 0)).sum(), active.flatten(1).any(1).sum())
    )


class PairedLeafEnergy:
    def __init__(self, t, dataset, records, pad):
        if len(records) != EXPECTED_PAIRS:
            raise ValueError(
                f"Expected {EXPECTED_PAIRS} unique train pairs; got {len(records)}"
            )
        if digest(records) != EXPECTED_SHA:
            raise ValueError(
                "Paired training manifest does not match the audited sample IDs and aligned rows"
            )
        self.t, self.pad = t, pad
        ix = np.asarray(
            [(r["reflectance_row"], r["transmittance_row"]) for r in records]
        )
        n = len(ix)
        self.x = torch.from_numpy(
            dataset.spectra[ix, :-1].reshape(n, 2, t.bandnum, t.bandwidth)
        )
        self.context = torch.from_numpy(dataset.props[ix])

    def begin_epoch(self, epoch, nsteps):
        seed = self.t.TRAINING_SEED + 173 * epoch
        self.generators = [
            torch.Generator().manual_seed(seed + i + 700001) for i in range(4)
        ]
        self.batches = torch.randperm(
            len(self.x), generator=self.generators[0]
        ).tensor_split(nsteps)

    def batch_loss(self, model, epoch, step):
        t = self.t
        ix = self.batches[step]
        if len(ix) == 0:
            return None
        raw = self.x[ix].to(t.device)
        masked = []
        usable = []
        for side in (0, 1):
            # Independent masks, balanced edge orientation. Each side keeps the training policy.
            v, ok = t.build_augmented_batch(
                raw[:, side], epoch, step + side, generator=self.generators[1 + side]
            )
            # Don't forward a nearly empty side: use the original input as a fixed anchor when possible.
            v = torch.where(ok[:, None, None], v, raw[:, side])
            masked.append(v)
            usable.append(t.usable_spectrum_mask(v))
        x = torch.stack(masked, 1)
        context = self.context[ix].flatten(0, 1).to(t.device)
        context, _ = t.apply_conditioning_schedule(
            context,
            self.pad,
            fixed_mode=t.TRAINING_CONDITIONING_MODE_INDEX,
            generator=self.generators[3],
            fixed_mode_spectrometer_dropout=t.SPECTROMETER_DROPOUT_ENABLED,
            fixed_mode_measurement_dropout=t.MEASUREMENT_MODE_DROPOUT_ENABLED,
        )
        with torch.amp.autocast(device_type=t.device.type, enabled=t.amp_enabled):
            pred, _ = model(x.flatten(0, 1), context)
        return penalty(x, pred.reshape_as(x), torch.stack(usable, 1))
