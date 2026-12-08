"""Check the public CPU inference CLI against saved development scores."""

from pathlib import Path
import json, tempfile, subprocess, sys
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    d = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    d = d[d.split == "dev"].head(100)
    with tempfile.TemporaryDirectory(prefix="phishing_inference_") as temp:
        inp = Path(temp) / "input.csv"
        out = Path(temp) / "scores.csv"
        d[["record_id", "canonical_url"]].to_csv(inp, index=False)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "score_urls.py"),
                str(inp),
                str(out),
                "--model",
                "hybrid",
            ],
            check=True,
        )
        a = pd.read_csv(out)
        b = pd.read_csv(ROOT / "outputs/hybrid_dev_scores.csv").head(100)
        assert a.record_id.tolist() == b.record_id.tolist()
        np.testing.assert_allclose(
            a.phishing_score, b.phishing_score, rtol=1e-4, atol=1e-6
        )
        threshold = json.loads((ROOT / "outputs/frozen_selection.json").read_text())[
            "thresholds"
        ]["hybrid"]["f1"]
        assert (a.predicted_phishing == (b.phishing_score >= threshold)).all()
        result = {
            "status": "passed",
            "n": 100,
            "split": "dev",
            "model": "hybrid",
            "max_cpu_gpu_score_difference": float(
                abs(a.phishing_score - b.phishing_score).max()
            ),
        }
        (ROOT / "outputs/cpu_inference_verification.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(result)


if __name__ == "__main__":
    main()
