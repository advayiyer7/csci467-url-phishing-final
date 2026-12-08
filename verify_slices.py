"""Independently recompute every saved slice metric from score CSVs, without models."""

from pathlib import Path
from urllib.parse import urlsplit
import json
import numpy as np, pandas as pd, tldextract
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    data = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    metrics = json.loads((OUT / "final_metrics.json").read_text())
    extract = tldextract.TLDExtract(
        suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None
    )
    checked = 0
    assert data.record_id.is_unique and data.canonical_url.is_unique
    assert data.groupby("domain_group").split.nunique().max() == 1
    for split in ["dev", "test"]:
        d = data[data.split == split].reset_index(drop=True)
        parsed = d.canonical_url.map(urlsplit)
        host = parsed.map(lambda p: p.hostname or "")
        masks = {
            "full": np.ones(len(d), bool),
            "https": parsed.map(lambda p: p.scheme == "https").to_numpy(),
            "https_root": parsed.map(
                lambda p: p.scheme == "https" and p.path in ("", "/")
            ).to_numpy(),
            "long_url": d.canonical_url.str.len().gt(100).to_numpy(),
            "hyphenated_legitimate": (
                host.str.contains("-") & d.y_phishing.eq(0)
            ).to_numpy(),
            "private_suffix": host.map(lambda h: extract(h).is_private).to_numpy(),
        }
        for name in sorted(set(r["model"] for r in metrics)):
            f = pd.read_csv(
                OUT / f"{name}_{split}_scores.csv", float_precision="round_trip"
            )
            assert f.record_id.tolist() == d.record_id.tolist()
            assert f.y_phishing.tolist() == d.y_phishing.tolist()
            for r in metrics:
                if r["split"] != split or r["model"] != name:
                    continue
                mask = masks[r["slice"]]
                y = f.y_phishing.to_numpy()[mask]
                s = f.phishing_score.to_numpy()[mask]
                p = s >= r["threshold"]
                tp = int(((y == 1) & p).sum())
                fp = int(((y == 0) & p).sum())
                tn = int(((y == 0) & ~p).sum())
                fn = int(((y == 1) & ~p).sum())
                got = {
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "accuracy": float((p == y).mean()) if len(y) else None,
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn) if tp + fn else None,
                    "fpr": fp / (fp + tn) if fp + tn else None,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                    "average_precision": (
                        float(average_precision_score(y, s)) if sum(y) else None
                    ),
                }
                for k, v in got.items():
                    if v is None:
                        assert r[k] is None, (split, name, r["slice"], k)
                    else:
                        assert abs(r[k] - v) < 1e-12, (split, name, r["slice"], k)
                checked += 1
    result = {
        "status": "passed",
        "all_metric_rows_recomputed": checked,
        "unique_ids_and_canonical_urls": True,
        "domain_disjointness": True,
    }
    (OUT / "slice_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
