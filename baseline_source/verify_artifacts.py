"""Independent checks on saved scores, metrics, source hashes and sample alignment."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from evaluation import align_predictions, select_thresholds

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    out = args.output_dir
    d = pd.read_csv(ROOT / "Rishi_Midterm_Handoff/data/url_only_with_splits.csv.gz")
    dev = d[d.split == "dev"].reset_index(drop=True)
    parts = dev.canonical_url.map(urlsplit)
    https = parts.map(lambda v: v.scheme == "https").to_numpy()
    root = parts.map(lambda v: v.path in ["", "/"]).to_numpy()
    masks = {
        "full_dev": np.ones(len(dev), dtype=bool),
        "https": https,
        "https_root": https & root,
    }
    result = json.loads((out / "metrics.json").read_text())
    threshold = json.loads((out / "thresholds.json").read_text())
    for model, policies in threshold.items():
        a = align_predictions(
            pd.read_csv(out / f"{model}_dev_scores.csv", float_precision="round_trip"),
            dev,
        )
        y, s = a.y_phishing.to_numpy(), a.phishing_score.to_numpy()
        if "f1" in policies:
            assert select_thresholds(y, s) == policies
        for m in [r for r in result if r["model"] == model]:
            mask = masks[m["slice"]]
            truth, score = y[mask], s[mask]
            pred = score >= m["threshold"]
            tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
            assert (tn, fp, fn, tp) == tuple(m[k] for k in ["tn", "fp", "fn", "tp"])
            assert m["n"] == len(truth)
            assert np.isclose(
                average_precision_score(truth, score),
                m["average_precision"],
                rtol=0,
                atol=1e-14,
            )
            assert np.isclose(
                f1_score(truth, pred, zero_division=0), m["f1"], rtol=0, atol=1e-14
            )
            if m["operating_point"] == "fpr_1pct" and m["slice"] == "full_dev":
                assert fp * 100 <= tn + fp
    sampled = pd.read_csv(out / "error_samples.csv", float_precision="round_trip")
    assert sampled.record_id.is_unique
    assert set(sampled.record_id).issubset(set(dev.record_id))
    assert (sampled.y_phishing != sampled.predicted_label).all()
    counts = sampled.groupby("error_type").size().to_dict()
    main_metrics = next(
        r
        for r in result
        if r["model"] == "lr"
        and r["slice"] == "full_dev"
        and r["operating_point"] == "f1"
    )
    assert counts.get("false_negative", 0) == min(20, main_metrics["fn"])
    assert counts.get("false_positive", 0) == min(20, main_metrics["fp"])
    main = pd.read_csv(
        out / "lr_dev_scores.csv", float_precision="round_trip"
    ).set_index("record_id")
    np.testing.assert_array_equal(
        main.loc[sampled.record_id, "phishing_score"], sampled.phishing_score
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["test_evaluated"] is False
    for name, expected in manifest["source_sha256"].items():
        assert (
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
        ), f"Source changed: {name}"
    assert (
        hashlib.sha256(
            (ROOT / "Rishi_Midterm_Handoff/shared_features.py").read_bytes()
        ).hexdigest()
        == manifest["shared_features_sha256"]
    )
    checks = dict(
        status="passed",
        metric_rows=len(result),
        prediction_files=len(threshold),
        sampled_errors=len(sampled),
        test_evaluated=False,
        checks=[
            "saved score alignment",
            "AP and confusion metrics recomputed",
            "F1 independently checked",
            "low-FPR constraint",
            "threshold reproducibility",
            "error sample alignment",
            "code and extractor hashes",
        ],
    )
    (out / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
