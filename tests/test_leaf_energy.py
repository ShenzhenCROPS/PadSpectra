import unittest
import torch
from leaf_energy import penalty, manifest


class LeafEnergyTest(unittest.TestCase):
    def test_gradients_only_where_padded_and_violating(self):
        # No quality-flag input: both-given, singly/doubly padded, below threshold, measured zero.
        x = torch.tensor(
            [
                [
                    [[0.8, 0.8, -1.0, -1.0, -1.0, -1.0, 0.0]],
                    [[0.8, -1.0, 0.8, -1.0, -1.0, -1.0, -1.0]],
                ]
            ],
            requires_grad=True,
        )
        p = torch.full_like(x, 0.8, requires_grad=True)
        with torch.no_grad():
            p[:, :, :, 4] = 0.2
        loss, counts = penalty(x, p, torch.ones(1, 2, dtype=torch.bool))
        self.assertEqual(counts.tolist(), [6, 4, 1])
        self.assertAlmostEqual(loss.item(), 4 * 0.6**2 / 6, places=5)
        loss.backward()
        self.assertIsNone(x.grad)
        self.assertEqual(
            p.grad[0, :, 0].gt(0).tolist(),
            [
                [False, False, True, True, False, True, False],
                [False, True, False, True, False, True, False],
            ],
        )
        empty, c = penalty(x, p, torch.tensor([[True, False]]))
        self.assertEqual(c.tolist(), [0, 0, 0])
        self.assertEqual(float(empty), 0)

    def test_training_only_unique_hemispherical_leaf_pairs(self):
        def r(sid, k, geo="Hemispherical", sample="Leaf"):
            return [
                f"Sample ID : {sid}",
                f"Spectral type : {k}",
                f"Sample : {sample}",
                f"Measurement geometry : {geo}",
                "Dataset : Example",
            ]

        R, T = "Reflectance", "Transmittance"
        rows = [
            r("a", R),
            r("a", T),
            r("b", R),
            r("b", R),
            r("b", T),
            r("c", R, "Directional"),
            r("c", T),
            r("d", R, sample="Soil"),
            r("d", T, sample="Soil"),
            r("", R),
            r("", T),
            r("e", R),
            r("e", T),
        ]
        self.assertEqual(
            [p["sample_id"] for p in manifest(rows, range(len(rows) - 1))], ["a"]
        )


if __name__ == "__main__":
    unittest.main()
