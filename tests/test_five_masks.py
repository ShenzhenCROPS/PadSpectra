import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import property_gate as gate


class GateTests(unittest.TestCase):
    def test_mean_of_scores_not_score_of_mean_predictions(self):
        # Averaging the predictions first would give R²=1, hiding the two bad masks.
        vals = {i: [1, i, i, i, i, 3 * i, -i] for i in range(20)}
        r, keep = gate.summarize(
            [vals, dict(list(vals.items())[:19])], [{}, {}], list(range(5))
        )
        np.testing.assert_allclose(r[0]["training_R2_per_mask"][:3], [1] * 3)
        self.assertLess(r[0]["mean_training_R2"], 0.5)
        self.assertEqual(keep, [False, False])
        self.assertIsNone(r[1]["mean_training_R2"])
        perfect = {i: [1, i, i, i, i, i, i] for i in range(20)}
        self.assertEqual(gate.summarize([perfect], [{}], list(range(5)))[1], [True])

    def test_common_scans_withholding_and_no_grad(self):
        n = 26
        y = torch.arange(n).float()
        x = torch.ones(n, 1, 8)
        x[:, 0, -1] = y
        c = torch.tensor([[[4.0, 5.0], [6.0, 7.0]]]).repeat(n, 1, 1)
        h = torch.tensor([[0, 1]]).repeat(n, 1)
        loader = DataLoader(
            TensorDataset(c, x, y, h, torch.stack([y, y], 1), h >= 0), batch_size=n
        )

        def aug(v, epoch, idx, generator):
            v = v.clone()
            v[:, :, idx] = -1
            ok = torch.arange(len(v)) != idx
            return v, ok

        t = SimpleNamespace(
            amp_enabled=False,
            validation_mask_seed=17,
            validation_mask_epoch=1000,
            build_augmented_batch=aug,
            move_batch_to_device=lambda b: b,
            apply_conditioning_schedule=lambda c, *a, **k: (c, None),
            TRAINING_CONDITIONING_MODE_INDEX=5,
            snv_transform=lambda v: v,
        )
        seen = []

        class Model(torch.nn.Module):
            def forward(self, v, c):
                assert not self.training and not torch.is_grad_enabled()
                assert (c[:, 0] == torch.tensor([4.0, 5.0])).all()
                expected = (c[:, 1] == torch.tensor([6.0, 7.0])).all() or (
                    c[:, 1] == 42
                ).all()
                assert expected
                seen.append(bool((c[:, 1] == 42).all()))
                return v, None

        class Head(torch.nn.Module):
            def forward_pairs(self, v, rows, h):
                return v[rows, -1]

        ids = list(range(n))
        ids[-1] = ids[-2]
        r, keep = gate.score(
            t,
            Model(),
            Head(),
            loader,
            ids,
            torch.tensor([1, -1]),
            {"target_heads": [{}, {}]},
            42,
        )
        self.assertEqual(seen.count(True), 5)
        self.assertEqual(seen.count(False), 5)
        self.assertEqual(keep, [True, True])
        for head in r:
            self.assertEqual(head["common_scans"], 21)
            self.assertEqual(head["distinct_training_specimens"], 20)
            self.assertEqual(head["training_R2_per_mask"], [1.0] * 5)


if __name__ == "__main__":
    unittest.main()
