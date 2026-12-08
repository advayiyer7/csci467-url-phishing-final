"""Validate Rishi's real predictions and apply the shared dev evaluator."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from evaluation import align_predictions, metrics, select_thresholds, markdown_table

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/rf_integration"
    )
    args = parser.parse_args()
    data = pd.read_csv(
        ROOT / "Rishi_Midterm_Handoff/data/url_only_with_splits.csv.gz",
        usecols=["record_id", "y_phishing", "canonical_url", "split"],
    )
    dev = data.loc[data.split == "dev"].reset_index(drop=True)
    aligned = align_predictions(
        pd.read_csv(args.predictions, float_precision="round_trip"), dev
    )
    y, s = dev.y_phishing.to_numpy(), aligned.phishing_score.to_numpy()
    thresholds = select_thresholds(y, s)
    parts = dev.canonical_url.map(urlsplit)
    https = parts.map(lambda p: p.scheme == "https").to_numpy()
    root = parts.map(lambda p: p.path in ["", "/"]).to_numpy()
    masks = {
        "full_dev": np.ones(len(dev), dtype=bool),
        "https": https,
        "https_root": https & root,
    }
    rows = [
        dict(
            model="rf",
            slice=name,
            operating_point=policy,
            **metrics(y[mask], s[mask], threshold),
        )
        for name, mask in masks.items()
        for policy, threshold in thresholds.items()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "rf_metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    (args.output_dir / "rf_thresholds.json").write_text(
        json.dumps(thresholds, indent=2) + "\n"
    )
    (args.output_dir / "rf_metrics.md").write_text(
        markdown_table(pd.DataFrame(rows)) + "\n"
    )
    aligned.to_csv(
        args.output_dir / "rf_dev_scores_aligned.csv", index=False, float_format="%.17g"
    )
    print(f"Validated {len(aligned):,} dev IDs and labels; wrote {args.output_dir}")


if __name__ == "__main__":
    main()
