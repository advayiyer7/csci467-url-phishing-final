import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import boundaries, select_thresholds, metrics, align_predictions


class EvaluationTests(unittest.TestCase):
    def test_ties_and_all_negative_against_brute_force(self):
        rng = np.random.default_rng(467)
        for _ in range(50):
            y = np.r_[0, 1, rng.integers(0, 2, 198)]
            scores = rng.choice([0.0, 0.1, 0.5, 0.9, 1.0], len(y))
            b = boundaries(y, scores)
            self.assertEqual(len(b), len(np.unique(scores)) + 1)
            self.assertEqual(int(b.iloc[0].tp + b.iloc[0].fp), 0)
            for row in b.itertuples():
                m = metrics(y, scores, row.threshold)
                self.assertEqual(
                    [m[k] for k in ["tp", "fp", "tn", "fn"]],
                    [row.tp, row.fp, row.tn, row.fn],
                )
            ts = select_thresholds(y, scores)
            brute = [metrics(y, scores, t) for t in b.threshold]
            f1best = sorted(brute, key=lambda m: (-m["f1"], m["fp"], -m["threshold"]))[
                0
            ]
            lowbest = sorted(
                [m for m in brute if m["fp"] * 100 <= (y == 0).sum()],
                key=lambda m: (-m["recall"], m["fp"], -m["threshold"]),
            )[0]
            self.assertEqual(ts["f1"], f1best["threshold"])
            self.assertEqual(ts["fpr_1pct"], lowbest["threshold"])
            self.assertAlmostEqual(
                metrics(y, scores, ts["f1"])["f1"], f1_score(y, scores >= ts["f1"])
            )

    def test_all_negative_required_for_low_fpr(self):
        y, s = [0, 1], [0.5, 0.5]
        ts = select_thresholds(y, s)
        self.assertGreater(ts["fpr_1pct"], 0.5)
        self.assertEqual(metrics(y, s, ts["fpr_1pct"])["fpr"], 0)
        self.assertIsNone(metrics(y, s, ts["fpr_1pct"])["precision"])

    def test_undefined_slices(self):
        m = metrics([], [], 0.5)
        for key in [
            "average_precision",
            "precision",
            "recall",
            "fpr",
            "f1",
            "accuracy",
        ]:
            self.assertIsNone(m[key])
        self.assertIsNone(metrics([0, 0], [0, 0], 0.5)["average_precision"])
        self.assertIsNone(metrics([1, 1], [1, 1], 0.5)["fpr"])

    def test_prediction_alignment_and_invalid_inputs(self):
        d = pd.DataFrame({"record_id": ["a", "b"], "y_phishing": [0, 1]})
        p = pd.DataFrame(
            {
                "record_id": ["b", "a"],
                "y_phishing": [1, 0],
                "phishing_score": [0.9, 0.1],
            }
        )
        self.assertEqual(align_predictions(p, d).record_id.tolist(), ["a", "b"])
        bad = [
            p.iloc[:1],
            p.assign(record_id=["b", "b"]),
            p.assign(y_phishing=[0, 1]),
            p.assign(phishing_score=[np.nan, 0.1]),
            p.assign(phishing_score=[2.0, 0.1]),
        ]
        for frame in bad:
            with self.assertRaises(ValueError):
                align_predictions(frame, d)


if __name__ == "__main__":
    unittest.main()
