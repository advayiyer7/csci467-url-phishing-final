"""Score canonical URLs with one of the saved three-model neural ensembles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neural import URLCNN, encode, predict, strip_scheme
from shared_features import make_features

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV containing canonical_url")
    parser.add_argument(
        "output", type=Path, help="Destination CSV for scores and labels"
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "hybrid", "cnn_no_scheme", "hybrid_no_scheme"],
        default="hybrid",
    )
    parser.add_argument("--operating-point", choices=["f1", "fpr_1pct"], default="f1")
    args = parser.parse_args()

    urls = pd.read_csv(args.input)
    if "canonical_url" not in urls or urls.canonical_url.isna().any():
        parser.error("Input must contain canonical_url with no missing values.")

    torch.set_num_threads(4)
    selection = json.loads((ROOT / "outputs/frozen_selection.json").read_text())
    member_scores = []
    for member in selection["neural"][args.model]["members"]:
        checkpoint = torch.load(
            ROOT / "outputs" / f"{member}.pt", weights_only=True, map_location="cpu"
        )
        config = checkpoint["config"]
        text = urls.canonical_url
        if config["removed"]:
            text = text.map(strip_scheme)
        encoded = encode(text, checkpoint["vocab"], config["length"])

        # Apply the training statistics stored with each model, never refit on input.
        features = make_features(urls.canonical_url, config["removed"]).to_numpy()
        features = ((features - checkpoint["mean"]) / checkpoint["scale"]).astype(
            "float32"
        )
        model = URLCNN(len(checkpoint["vocab"]) + 2, config["numeric_dim"])
        model.load_state_dict(checkpoint["state"])
        member_scores.append(predict(model, encoded, features, "cpu"))

    scores = np.mean(member_scores, axis=0)
    threshold = selection["thresholds"][args.model][args.operating_point]
    result = pd.DataFrame(
        {
            "phishing_score": scores,
            "predicted_phishing": (scores >= threshold).astype(int),
        }
    )
    if "record_id" in urls:
        result.insert(0, "record_id", urls.record_id)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
