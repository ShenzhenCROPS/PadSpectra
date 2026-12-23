"""CPU-only integration check: exhaust all phases using a disposable dataset."""

import os
import sys
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np


def main():
    with tempfile.TemporaryDirectory(prefix="padspec-v2-smoke-") as tmp:
        root = Path(tmp)
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            PADSPECTRA_DATA_DIR=tmp,
            PADSPECTRA_RUNS_DIR=tmp,
            PADSPECTRA_TRAINING_VARIANT=sys.argv[1],
        )
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import trainpadspecmodel_new as t

        lab = "Leaf mass per area"
        rows = [
            [
                "Dataset : Smoke",
                "Sample : Leaf",
                "Spectral type : Reflectance",
                "Spectrometer : Spec",
                "Measurement geometry : Directional",
                f"Sample ID : S{i}",
                f"{lab} : {10 + i} g/m2",
            ]
            for i in range(68)
        ]
        rows[1][5] = rows[0][5]  # two scans of training specimen S0
        del rows[2][5]  # unresolved training specimen
        rows[40][5] = rows[0][5]  # validation overlap must not veto a training specimen
        for i in [0, 1, 4, 5, 40, 41]:
            rows[i][4] = "Measurement geometry : Hemispherical"
        rows[4][5] = rows[5][5]
        for i in [1, 5, 40]:
            rows[i][2] = "Spectral type : Transmittance"
        import leaf_energy as energy

        energy.EXPECTED_PAIRS = 2
        pairs = energy.manifest(rows, range(40))
        assert [(p["reflectance_row"], p["transmittance_row"]) for p in pairs] == [
            (0, 1),
            (4, 5),
        ]
        energy.EXPECTED_SHA = energy.digest(pairs)

        def save(file, data):
            (root / file).write_text(json.dumps(data))

        save("metadata.json", rows)
        save(
            "processing_manifest.json",
            dict(profile="smoke", minimum_property_variant_count=40),
        )
        save(
            "target_schema.json",
            {"target_properties": [dict(sample="Leaf", label=lab, unit="g/m2")]},
        )
        part = {}
        for name, a, b in [("train", 0, 40), ("validation", 40, 44), ("test", 44, 68)]:
            part[name] = dict(
                rows=b - a,
                indices=list(range(a, b)),
                dataset_row_counts={"Smoke": b - a},
                dataset_labels=["Smoke"],
            )
        save(
            "split_indices.json",
            dict(
                row_count=68,
                processing_profile="smoke",
                partitions=part,
                partition_statistics={
                    "train": {
                        "target_counts": {lab: 40},
                        "target_units": {lab: ["g/m2"]},
                    }
                },
            ),
        )
        with h5py.File(root / "spectra.h5", "w") as hf:
            hf["wavelength"] = np.arange(350, 2501)
            x = np.random.default_rng(6).random((68, 2151)).astype("float32")
            x[:, 0] = -1
            x[:, 75] = 0
            hf["spectra"] = x
        t.num_epochs = 4
        t.initial_schedule_end_epoch = 4
        t.lr_plateau_end_epoch = 1
        t.property_start_epoch = 2
        t.property_joint_epoch = 3
        t.property_prune_epoch = 4
        t.validation_interval = t.checkpoint_interval = t.metrics_flush_interval = 1
        t.ema_update_interval = 1
        t.num_workers = 0
        t.batchsize = 32
        t.main()
        import torch

        ckpt = torch.load(
            t.WEIGHTS_DIR / "training_checkpoint_180_latest.pth",
            map_location="cpu",
            weights_only=True,
        )
        assert ckpt["training_variant"] == sys.argv[1]
        assert ckpt["epoch"] == 4
        if t.PROPERTY_CONSTRAINT_ENABLED:
            report = json.loads(
                (t.LOSS_DIR / "property_gate_before_epoch_4.json").read_text()
            )
            assert (
                len(report) == 1 and report[0]["distinct_training_specimens"] == 37
            ), report
            assert report[0]["split"] == "train" and "validation_R2" not in report[0]
            assert (
                len(set(report[0]["mask_seeds"]))
                == len(report[0]["training_R2_per_mask"])
                == 5
            )
            assert np.isclose(
                report[0]["mean_training_R2"],
                np.mean(report[0]["training_R2_per_mask"]),
            )
            head = ckpt["property_predictor_state_dict"]
            assert head["weight"].shape == (1, 2150) and head["pruned"].item()
            assert head["enabled"].item() == (report[0]["decision"] == "keep")
        else:
            assert ckpt["property_predictor_state_dict"] is None
            assert not list(t.LOSS_DIR.glob("property_gate_*.json"))
        audit = [
            json.loads(s)
            for s in (t.LOSS_DIR / "leaf_energy_training_metrics.jsonl")
            .read_text()
            .splitlines()
        ]
        assert len(audit) == 4 and all(
            a["pairs_scheduled"] == 2 and a["eligible_points"] > 0 for a in audit
        )
        assert ckpt["leaf_energy"]["manifest_sha256"] == energy.EXPECTED_SHA
        from evaluate_reconstruction import load_test_data, evaluate_window
        from infer_padspectra import encode_context, load_model

        cpu = torch.device("cpu")
        model, context = load_model(
            t.WEIGHTS_DIR / "training_checkpoint_180_best_validation.pth", None, cpu
        )
        raw, metadata, lucas, split = load_test_data(root)
        assert split == ckpt["split"]["split_index_sha256"]
        for mode in ["full", "no-num"]:
            encoded = encode_context(metadata, context, mode)
            result = evaluate_window(model, encoded, raw, lucas, (500, 1100), 8, cpu)
            assert result["eligible_rows"] == result["tested_rows"] == 24
            assert np.isfinite(result["rmse"])
        print("Training, checkpoint round-trip and independent scoring passed.")


if __name__ == "__main__":
    main()
