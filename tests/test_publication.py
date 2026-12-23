"""Offline checks for the six published EMA checkpoints and evaluation protocol."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from evaluate_reconstruction import WINDOWS, padding_metrics, window_masks
from infer_padspectra import (
    complete_batch,
    encode_context,
    load_model,
    model_from_checkpoint,
    reconstruct_file,
)
from trainpadspecmodel_new import DatasetPropertyLinearPredictor

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
CPU = torch.device("cpu")
ROWS = [
    [
        "Sample : Leaf",
        "Spectral type : Reflectance",
        "Measurement geometry : Hemispherical",
        "Leaf mass per area : 120 g/m2",
    ]
]


@pytest.mark.parametrize("model_name", ["A", "A-PC"])
@pytest.mark.parametrize("seed", [20260804, 20260805, 20260806])
def test_publication_checkpoint(model_name, seed):
    path = WEIGHTS / f"{model_name}_seed{seed}.pth"
    manifest = (WEIGHTS / "SHA256SUMS").read_text().splitlines()
    assert f"{sha256(path.read_bytes()).hexdigest()}  {path.name}" in manifest
    ck = torch.load(path, map_location="cpu", weights_only=True)
    constrained = model_name == "A-PC"
    assert ck["training_seed"] == seed
    assert ck["training_variant"] == (
        "flexible_predictor_dense_ffn" if constrained else "flexible_pure_dense_ffn"
    )
    assert ck["property_constraint_enabled"] == constrained
    assert ck["checkpoint_type"] == "best_validation"
    assert ck["validation_weights"] == "ema"
    assert ck["inference_only"]
    # A resumable training run or its logs must never replace a public export.
    fields = {
        "training_variant", "training_seed", "feed_forward_type", "conditioning_mode",
        "checkpoint_type", "epoch", "validation_weights", "context", "ema_model_state_dict",
        "inference_only", "bandwidth", "bandnum", "missing_value", "split",
        "property_constraint_enabled",
    }
    if constrained:
        fields.update({
            "target_heads", "target_names", "ema_property_predictor_state_dict",
            "target_mean", "target_std",
        })
    assert set(ck) == fields
    assert set(ck["split"]) == {"split_index_sha256"}
    assert (ck["bandnum"], ck["bandwidth"], ck["missing_value"]) == (43, 50, -1)
    if constrained:
        n = len(ck["target_heads"])
        predictor = DatasetPropertyLinearPredictor(2150, n)
        predictor.load_state_dict(ck["ema_property_predictor_state_dict"], strict=True)
        assert predictor.pruned.item() and 0 < predictor.enabled.sum().item() < n
        assert len(ck["target_mean"]) == len(ck["target_std"]) == n
        assert min(ck["target_std"]) > 0
    else:
        assert "ema_property_predictor_state_dict" not in ck
    model, context = model_from_checkpoint(ck, None, CPU)
    batch = np.full((1, 2151), 0.3, dtype=np.float32)
    batch[0, 49] = 0
    batch[0, 50:100] = -1  # An isolated missing band with observed neighbors.
    batch[0, 101:109] = -1
    batch[0, -1] = -1
    for mode in ("full", "no-num"):
        encoded = encode_context(ROWS, context, mode)
        assert bool((encoded[:, 4:] == context["pad_index"]).all()) == (
            mode == "no-num"
        )
        result = complete_batch(model, batch, encoded, CPU)
        np.testing.assert_array_equal(result[batch >= 0], batch[batch >= 0])
        assert np.isfinite(result).all()
        assert not (result[batch < 0] == -1).any()
        assert result[0, -1] == pytest.approx(0.3)


def test_hdf5_reconstruction_and_invalid_inputs(tmp_path):
    model, context = load_model(WEIGHTS / "A_seed20260804.pth", None, CPU)
    args = SimpleNamespace(
        metadata=tmp_path / "metadata.json",
        spectra=tmp_path / "input.h5",
        output=tmp_path / "out.h5",
        mode="no-num",
        batch_size=1,
    )
    args.metadata.write_text(json.dumps(ROWS))
    batch = np.full((1, 2150), -1, dtype=np.float32)
    batch[0, :400] = 0
    with h5py.File(args.spectra, "w") as f:
        f["spectra"] = batch
        f["wavelength"] = np.arange(350, 2500)
    reconstruct_file(args, model, context, CPU)
    with h5py.File(args.output, "r") as f:
        assert np.isfinite(f["spectra"][:]).all()
        np.testing.assert_array_equal(f["spectra"][:, :400], batch[:, :400])
    with pytest.raises(FileExistsError):
        reconstruct_file(args, model, context, CPU)
    for bad in (-2, np.inf, np.nan, -1):
        batch[0, 399] = bad
        with pytest.raises(ValueError):
            complete_batch(model, batch, encode_context(ROWS, context, "full"), CPU)


def test_window_masks_exclude_invalid_targets_and_clip_lucas():
    assert len(WINDOWS) == len(set(WINDOWS)) == 20
    assert sum(len(w) == 4 for w in WINDOWS) == 5
    raw = np.ones((3, 2151), dtype=np.float32)
    raw[0, 99] = 0
    raw[0, 777] = -1
    raw[1, 400] = -1
    lucas = np.array([False, False, True])
    rows, obs, target = window_masks(raw, lucas, (350, 750))
    assert rows.tolist() == [0]
    assert obs.tolist() == list(range(401))
    assert not target[0, :401].any() and not target[0, 777] and target[0, -1]
    rows, obs, target = window_masks(raw, lucas, (400, 750, 1700, 2500))
    assert rows.tolist() == [0, 2]
    assert not target[1, :100].any() and not target[:, -1].any()
    assert target[:, 402:777].all() and not target[:, obs].any()


def test_metrics_use_only_withheld_values():
    raw = np.array([[1.0, 0.0, 99.0], [1.0, 1.0, np.nan]])
    pred = np.array([[0.0, 1.0, -88.0], [1.0, 1.0, 0.0]])
    stats = padding_metrics(raw, pred, np.isfinite(raw) & (raw <= 1), 1)
    assert stats["target_values"] == 4
    assert stats["rmse"] == pytest.approx(np.sqrt(0.5))
    assert stats["mae"] == 0.5
    assert stats["masked_sam_mean_deg"] == pytest.approx(45.0)
