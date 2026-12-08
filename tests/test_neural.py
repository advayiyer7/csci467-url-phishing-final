import unittest, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural import (
    URLCNN,
    encode,
    vocabulary,
    strip_scheme,
    train_epoch,
    predict,
    seed_all,
)
from shared_features import make_features

torch.set_num_threads(2)


class NeuralTests(unittest.TestCase):
    def test_unknown_and_prefix(self):
        v = vocabulary(["abc"])
        a = encode(["abzlong"], v, 3)
        self.assertEqual(a.tolist(), [[v["a"], v["b"], 1]])

    def test_padding_after_training(self):
        seed_all(1)
        m = URLCNN(10, 0)
        x = np.array([[2, 3, 4, 0, 0, 0, 0], [4, 3, 2, 3, 2, 0, 0]], dtype=np.int32)
        n = np.zeros((2, 1), dtype="float32")
        y = np.array([0, 1])
        o = torch.optim.Adam(m.parameters(), lr=0.01)
        for _ in range(3):
            train_epoch(m, x, n, y, o, "cpu", np.random.default_rng(1))
        a = predict(m, x, n, "cpu")
        b = predict(m, np.pad(x, ((0, 0), (0, 30))), n, "cpu")
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

    def test_scheme_flip(self):
        a = pd.Series(["http://example.com/a?x=1", "https://shop.example.org/"])
        b = a.map(
            lambda u: (
                "https://" + u[7:] if u.startswith("http://") else "http://" + u[8:]
            )
        )
        self.assertEqual(a.map(strip_scheme).tolist(), b.map(strip_scheme).tolist())
        pd.testing.assert_frame_equal(make_features(a, True), make_features(b, True))


if __name__ == "__main__":
    unittest.main()
