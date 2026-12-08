"""Independently recompute RF metrics from saved aligned scores and check artifacts."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from evaluation import align_predictions, select_thresholds
from run_experiments import ROOT, HANDOFF, sha, load_and_validate
from urllib.parse import urlsplit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    a = p.parse_args()
    out = a.output_dir
    _, dev, _ = load_and_validate()
    y = dev.y_phishing.to_numpy()
    parts = dev.canonical_url.map(urlsplit)
    https = parts.map(lambda x: x.scheme == "https").to_numpy()
    root = parts.map(lambda x: x.path in ["", "/"]).to_numpy()
    masks = {
        "full_dev": np.ones(len(y), dtype=bool),
        "https": https,
        "https_root": https & root,
    }
    thresholds = json.loads((out / "rf_thresholds.json").read_text())
    rows = json.loads((out / "rf_metrics.json").read_text())
    for name in ["rf", "rf_no_scheme"]:
        scores = align_predictions(
            pd.read_csv(out / f"{name}_dev_scores.csv", float_precision="round_trip"),
            dev,
        ).phishing_score.to_numpy()
        assert select_thresholds(y, scores) == thresholds[name]
        tuning = pd.read_csv(out / f"{name}_tuning.csv")
        assert len(tuning) == 6 and tuning.fit_completed.all()
        selected = json.loads((out / "rf_selected_models.json").read_text())[name]
        assert np.isclose(
            selected["dev_average_precision"],
            tuning.dev_average_precision.max(),
            rtol=0,
            atol=1e-15,
        )
        for r in [v for v in rows if v["model"] == name]:
            mask = masks[r["slice"]]
            truth = y[mask]
            s = scores[mask]
            pred = s >= r["threshold"]
            tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
            assert (tn, fp, fn, tp) == tuple(r[k] for k in ["tn", "fp", "fn", "tp"])
            assert np.isclose(
                average_precision_score(truth, s),
                r["average_precision"],
                rtol=0,
                atol=1e-14,
            )
            assert np.isclose(f1_score(truth, pred), r["f1"], rtol=0, atol=1e-14)
            if r["operating_point"] == "fpr_1pct":
                assert fp * 100 <= tn + fp
    samples = pd.read_csv(out / "rf_error_samples.csv", float_precision="round_trip")
    assert (
        samples.record_id.is_unique
        and (samples.y_phishing != samples.predicted_label).all()
    )
    predictions = pd.read_csv(
        out / "rf_dev_scores.csv", float_precision="round_trip"
    ).set_index("record_id")
    np.testing.assert_array_equal(
        predictions.loc[samples.record_id, "phishing_score"], samples.phishing_score
    )
    assert len(samples) == 40
    manifest = json.loads((out / "rf_manifest.json").read_text())
    assert manifest["test_evaluated"] is False
    for name, h in manifest["source_sha256"].items():
        assert sha(ROOT / name) == h, name
    assert sha(HANDOFF / "shared_features.py") == manifest["shared_features_sha256"]
    result = dict(
        status="passed",
        candidates=12,
        prediction_files=2,
        metric_rows=len(rows),
        sampled_errors=len(samples),
        test_evaluated=False,
        checks=[
            "best AP selected",
            "saved score alignment",
            "threshold reproducibility",
            "independent AP/F1/confusion counts",
            "FPR constraint",
            "error score alignment",
            "source hashes",
        ],
    )
    (out / "rf_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
