"""EMA in-sample pruning score, using training rows only, grouped by specimen."""

from collections import defaultdict

import numpy as np
import torch

MASK_COUNT = 5
MIN_SPECIMENS = 20
R2_CUTOFF = 0.5


def mask_seeds(base):
    return [base + 1009 * i for i in range(MASK_COUNT)]


def training_cohort(rows, train_indices, seed):
    # Mix dataset blocks deterministically without consuming the optimizer's RNG.
    order = np.random.default_rng(seed).permutation(train_indices)
    ids = [
        next(
            (
                s.removeprefix("Sample ID : ")
                for s in rows[i]
                if s.startswith("Sample ID : ")
            ),
            None,
        )
        for i in order
    ]
    return order, ids


def summarize(values, heads, seeds):
    report, keep = [], []
    for h, head in enumerate(heads):
        # Each specimen has one count for its common scans, one label sum and five prediction sums.
        pairs = np.asarray(
            [np.asarray(v[1:], dtype=np.float64) / v[0] for v in values[h].values()]
        )
        n = len(pairs)
        r2 = None
        scores = [None] * MASK_COUNT
        if n < MIN_SPECIMENS:
            reason = "fewer_than_20_distinct_training_specimens"
        elif not np.isfinite(pairs).all():
            raise ValueError(f"Nonfinite gate predictions or labels: {head}")
        else:
            y, p = pairs[:, 0], pairs[:, 1:]
            sst = np.square(y - y.mean()).sum()
            if sst <= 1e-12:
                reason = "constant_training_target_at_gate"
            else:
                scores = (1 - np.square(y[:, None] - p).sum(axis=0) / sst).tolist()
                r2 = float(np.mean(scores))
                reason = "keep" if r2 >= R2_CUTOFF else "below_mean_R2_threshold"
        keep.append(reason == "keep")
        report.append(
            {
                **head,
                "split": "train",
                "distinct_training_specimens": n,
                "common_scans": sum(int(v[0]) for v in values[h].values()),
                "mask_seeds": seeds,
                "training_R2_per_mask": scores,
                "mean_training_R2": r2,
                "decision": reason,
            }
        )
    return report, keep


@torch.inference_mode()
def score(t, model, predictor, loader, ids, slot_by_head, metadata, pad):
    # The dedicated training scorer must return the fixed train permutation in order.
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Property gate needs ordered training rows")
    values = [
        defaultdict(lambda: [0.0] * (2 + MASK_COUNT)) for _ in metadata["target_heads"]
    ]
    seeds = mask_seeds(t.validation_mask_seed)
    model.eval()
    predictor.eval()
    cursor = 0
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if t.amp_enabled else []
    ):
        torch.manual_seed(t.validation_mask_seed)
        generators = [torch.Generator().manual_seed(seed) for seed in seeds]
        for batch_index, batch in enumerate(loader):
            context, spectra, _, heads, targets, mask = t.move_batch_to_device(batch)
            xs, common = (
                [],
                torch.ones(len(spectra), device=spectra.device, dtype=torch.bool),
            )
            for i, generator in enumerate(generators):
                for _ in range(64):
                    x, usable = t.build_augmented_batch(
                        spectra,
                        t.validation_mask_epoch,
                        batch_index + i,
                        generator=generator,
                    )
                    if not any(torch.equal(x, other) for other in xs):
                        break
                else:
                    raise RuntimeError(
                        f"Could not produce five distinct masks in gate batch {batch_index}"
                    )
                xs.append(x)
                common &= usable
            row_ids = ids[cursor : cursor + len(spectra)]
            cursor += len(spectra)
            context, _ = t.apply_conditioning_schedule(
                context,
                pad,
                fixed_mode=t.TRAINING_CONDITIONING_MODE_INDEX,
                fixed_mode_measurement_dropout=False,
                mask_optional_context=False,
            )
            valid = (
                mask
                & common[:, None]
                & torch.tensor([i is not None for i in row_ids], device=spectra.device)[
                    :, None
                ]
            )
            slots = (
                slot_by_head[heads]
                if t.TRAINING_CONDITIONING_MODE_INDEX
                else torch.full_like(heads, -1)
            )
            for slot in slots[valid].unique().tolist():
                rows, cols = (valid & (slots == slot)).nonzero(as_tuple=True)
                distinct, inverse = torch.unique(rows, sorted=True, return_inverse=True)
                context_for_score = context.index_select(0, distinct)
                if slot >= 0:
                    context_for_score[:, slot] = pad
                predictions = []
                hh = heads[rows, cols]
                with torch.amp.autocast(
                    device_type=spectra.device.type, enabled=t.amp_enabled
                ):
                    for x in xs:
                        pred_spectra, _ = model(
                            x.index_select(0, distinct), context_for_score
                        )
                        predictions.append(
                            predictor.forward_pairs(
                                t.snv_transform(pred_spectra.flatten(1)), inverse, hh
                            ).float()
                        )
                pred_rows = torch.stack(predictions, dim=1).tolist()
                for i, h, y, ps in zip(
                    rows.tolist(), hh.tolist(), targets[rows, cols].tolist(), pred_rows
                ):
                    rec = values[h][row_ids[i]]
                    rec[0] += 1
                    rec[1] += y
                    for k, p in enumerate(ps):
                        rec[2 + k] += p
    assert cursor == len(ids)
    return summarize(values, metadata["target_heads"], seeds)


@torch.no_grad()
def apply_gate(keep, model, ema, optimizer):
    if model.pruned.item():
        raise RuntimeError("Attempt to apply property gate twice")
    for m in (model, ema):
        m.enabled.copy_(
            torch.as_tensor(keep, dtype=torch.bool, device=m.enabled.device)
        )
        m.pruned.fill_(True)
    # Adam momentum must not continue changing dropped heads.
    for parameter in (model.weight, model.bias):
        for tensor in optimizer.state.get(parameter, {}).values():
            if torch.is_tensor(tensor) and tensor.shape == parameter.shape:
                tensor[~model.enabled] = 0
