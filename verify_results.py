"""Independent artifact and metric audit; never calls a model or reselects from test."""

from pathlib import Path
import ast
import json, hashlib
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from evaluation import select_thresholds
from shared_features import make_features
from neural import strip_scheme

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def verify_frozen_files(root, hashes):
    """Accept formatting changes only when the original source and syntax agree."""
    reformatted = []
    for relative_path, expected_hash in hashes.items():
        current = root / relative_path
        if hashlib.sha256(current.read_bytes()).hexdigest() == expected_hash:
            continue

        # Keep the original gate intact: data and weights must match byte for byte.
        original = root / "provenance/evaluated_source" / relative_path
        if current.suffix != ".py" or not original.is_file():
            raise ValueError(f"Frozen file changed: {relative_path}")
        if hashlib.sha256(original.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Archived source hash mismatch: {relative_path}")
        original_tree = ast.dump(
            ast.parse(original.read_text()), include_attributes=False
        )
        current_tree = ast.dump(
            ast.parse(current.read_text()), include_attributes=False
        )
        if original_tree != current_tree:
            raise ValueError(f"Source logic changed after evaluation: {relative_path}")
        reformatted.append(relative_path)
    return reformatted


def main():
    data = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    rows = json.loads((OUT / "final_metrics.json").read_text())
    frozen = json.loads((OUT / "frozen_selection.json").read_text())
    reformatted = verify_frozen_files(ROOT, frozen["hashes"])
    checked = 0
    for split in ["dev", "test"]:
        frame = data[data.split == split].reset_index(drop=True)
        for name in sorted(set(r["model"] for r in rows)):
            f = pd.read_csv(
                OUT / f"{name}_{split}_scores.csv", float_precision="round_trip"
            )
            assert (
                f.record_id.is_unique
                and f.record_id.tolist() == frame.record_id.tolist()
            )
            assert np.array_equal(f.y_phishing, frame.y_phishing)
            y = f.y_phishing.to_numpy()
            s = f.phishing_score.to_numpy()
            if split == "dev" and name not in ["majority", "http_rule"]:
                t = select_thresholds(y, s)
                for k, v in t.items():
                    assert abs(v - frozen["thresholds"][name][k]) < 1e-12, (name, k)
            for r in rows:
                if r["split"] != split or r["model"] != name or r["slice"] != "full":
                    continue
                pred = s >= r["threshold"]
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                assert [int(tn), int(fp), int(fn), int(tp)] == [
                    r["tn"],
                    r["fp"],
                    r["fn"],
                    r["tp"],
                ]
                assert (
                    abs(average_precision_score(y, s) - r["average_precision"]) < 1e-12
                )
                assert abs(f1_score(y, pred, zero_division=0) - r["f1"]) < 1e-12
                checked += 1
    # Exhaustively verify scheme removal on all train+dev rows.
    pool = data[data.split != "test"]
    flipped = pool.canonical_url.map(
        lambda u: "http://" + u[8:] if u.startswith("https://") else "https://" + u[7:]
    )
    assert pool.canonical_url.map(strip_scheme).equals(flipped.map(strip_scheme))
    pd.testing.assert_frame_equal(
        make_features(pool.canonical_url, True), make_features(flipped, True)
    )
    # Retained numerical/text baselines must reproduce the midterm development results.
    old = json.loads((ROOT / "baselines/team_metrics.json").read_text())
    for r in old:
        if r["slice"] != "full_dev" or r["model"] == "nonroot_diagnostic":
            continue
        now = next(
            n
            for n in rows
            if n["split"] == "dev"
            and n["slice"] == "full"
            and n["model"] == r["model"]
            and n["operating_point"] == r["operating_point"]
        )
        for k in ["average_precision", "f1", "fp", "fn"]:
            assert abs(r[k] - now[k]) < 1e-10, (r["model"], k)
    result = dict(
        status="passed",
        full_metric_rows_independently_recomputed=checked,
        prediction_files=24,
        scheme_flip_invariance_rows=len(pool),
        midterm_baseline_metric_parity=True,
        source_data_model_hashes_verified=True,
        formatting_only_source_files=reformatted,
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
