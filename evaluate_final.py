"""Freeze development choices, then perform a single reserved-test evaluation."""

from pathlib import Path
import argparse, hashlib, json, time, platform
from urllib.parse import urlsplit
import joblib, numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from neural import URLCNN, encode, predict, strip_scheme
from shared_features import make_features, _EXTRACT
from evaluation import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    neural = json.loads((OUT / "neural_selection.json").read_text())
    assert len(neural) == 4
    paths = [
        ROOT / "data/url_only_with_splits.csv.gz",
        OUT / "char_no_scheme.joblib",
    ] + list((ROOT / "baselines").glob("*.joblib"))
    paths += [OUT / (name + ".pt") for m in neural.values() for name in m["members"]]
    # Record the exact implementation used before looking at test predictions.
    paths += [
        ROOT / "neural.py",
        ROOT / "shared_features.py",
        ROOT / "evaluation.py",
        ROOT / "evaluate_final.py",
    ]
    thresholds = json.loads((ROOT / "baselines/thresholds.json").read_text())
    thresholds.update(json.loads((ROOT / "baselines/rf_thresholds.json").read_text()))
    thresholds["char_no_scheme"] = json.loads(
        (OUT / "char_no_scheme_selection.json").read_text()
    )["thresholds"]
    for name, r in neural.items():
        thresholds[name] = r["thresholds"]
    final = dict(
        neural=neural,
        thresholds=thresholds,
        hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
        selected_neural=max(["cnn", "hybrid"], key=lambda n: neural[n]["dev_ap"]),
        selection_basis="development only",
        frozen_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    target = OUT / "frozen_selection.json"
    if target.exists():
        raise RuntimeError("Selection already frozen; do not overwrite.")
    write(target, final)
    print("Selection frozen before test features/predictions.", flush=True)


def slices(frame):
    parsed = frame.canonical_url.map(urlsplit)
    https = parsed.map(lambda x: x.scheme == "https").to_numpy()
    root = parsed.map(lambda x: x.path in ("", "/")).to_numpy()
    host = parsed.map(lambda x: x.hostname or "")
    return {
        "full": np.ones(len(frame), dtype=bool),
        "https": https,
        "https_root": https & root,
        "long_url": (frame.canonical_url.str.len() > 100).to_numpy(),
        "hyphenated_legitimate": (
            host.str.contains("-") & (frame.y_phishing == 0)
        ).to_numpy(),
        "private_suffix": host.map(lambda h: _EXTRACT(h).is_private).to_numpy(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    assert not (
        OUT / "final_metrics.json"
    ).exists(), "Test evaluation already exists; no overwrite."
    frozen = json.loads((OUT / "frozen_selection.json").read_text())
    for rel, h in frozen["hashes"].items():
        assert sha(ROOT / rel) == h, rel
    torch.set_num_threads(6)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    results = []
    timings = []
    slicesizes = []
    all_scores = {}
    error_tables = []
    # Thresholds come from the frozen development choices, including on test slices.
    for split in ["dev", "test"]:
        frame = data[data.split == split].reset_index(drop=True)
        y = frame.y_phishing.to_numpy()
        masks = slices(frame)
        fx = {
            v: make_features(frame.canonical_url, remove_scheme=v)
            for v in [False, True]
        }
        scores = {}
        for model_name in [
            "lr",
            "rf",
            "lr_no_scheme",
            "rf_no_scheme",
            "char_tfidf_lr",
            "char_no_scheme",
        ]:
            path = (
                OUT / "char_no_scheme.joblib"
                if model_name == "char_no_scheme"
                else ROOT / "baselines" / f"{model_name}.joblib"
            )
            model = joblib.load(path)
            if model_name.startswith("char"):
                x = (
                    frame.canonical_url.map(strip_scheme)
                    if model_name == "char_no_scheme"
                    else frame.canonical_url
                )
            else:
                x = fx["no_scheme" in model_name]
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1
            with threadpool_limits(limits=1):
                scores[model_name] = model.predict_proba(x)[:, 1]
                if split == "dev":
                    times = []
                    for _ in range(5):
                        start = time.perf_counter()
                        model.predict_proba(x)
                        times.append(time.perf_counter() - start)
                    timings.append(
                        dict(
                            model=model_name,
                            device="cpu",
                            median_batch_seconds=float(np.median(times)),
                            batch_size=len(frame),
                            scope="Precomputed numerical features; text transformation included for character LR.",
                        )
                    )
        for name, selection in frozen["neural"].items():
            members = []
            loaded = []
            for member in selection["members"]:
                b = torch.load(
                    OUT / (member + ".pt"), map_location="cpu", weights_only=True
                )
                cfg = b["config"]
                urls = (
                    frame.canonical_url.map(strip_scheme)
                    if cfg["removed"]
                    else frame.canonical_url
                )
                x = encode(urls, b["vocab"], cfg["length"])
                nf = (
                    (fx[cfg["removed"]].to_numpy() - np.array(b["mean"]))
                    / np.array(b["scale"])
                ).astype("float32")
                model = URLCNN(len(b["vocab"]) + 2, cfg["numeric_dim"]).to(device)
                model.load_state_dict(b["state"])
                s = predict(model, x, nf, device)
                if split == "dev":
                    expected = np.load(OUT / (member + "_dev.npy"))
                    np.testing.assert_allclose(s, expected, rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(
                        predict(model, x[:100], nf[:100], device),
                        s[:100],
                        rtol=1e-5,
                        atol=1e-6,
                    )
                members.append(s)
                loaded.append((model, x, nf))
            scores[name] = np.mean(members, axis=0)
            if split == "dev":
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    for model, x, nf in loaded:
                        predict(model, x, nf, device)
                    times.append(time.perf_counter() - start)
                timings.append(
                    dict(
                        model=name,
                        device=device,
                        median_batch_seconds=float(np.median(times)),
                        batch_size=len(frame),
                        scope="Three-member ensemble; character encoding and numerical features precomputed.",
                    )
                )
        scores["majority"] = np.zeros(len(frame))
        scores["http_rule"] = frame.canonical_url.map(
            lambda u: float(urlsplit(u).scheme == "http")
        ).to_numpy()
        for name, s in scores.items():
            assert np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all()
            pd.DataFrame(
                dict(record_id=frame.record_id, y_phishing=y, phishing_score=s)
            ).to_csv(
                OUT / f"{name}_{split}_scores.csv", index=False, float_format="%.17g"
            )
            policies = (
                {"fixed_rule": 0.5}
                if name in ["majority", "http_rule"]
                else frozen["thresholds"][name]
            )
            for sl, mask in masks.items():
                for op, t in policies.items():
                    results.append(
                        dict(
                            split=split,
                            model=name,
                            slice=sl,
                            operating_point=op,
                            **metrics(y[mask], s[mask], t),
                        )
                    )
            if split == "dev" and name in [
                "cnn",
                "hybrid",
                "cnn_no_scheme",
                "hybrid_no_scheme",
            ]:
                pred = s >= policies["f1"]
                f = frame[
                    ["record_id", "canonical_url", "domain_group", "y_phishing"]
                ].copy()
                f["score"] = s
                f["prediction"] = pred.astype(int)
                f["model"] = name
                for kind, mask in [
                    ("FP", (pred == 1) & (y == 0)),
                    ("FN", (pred == 0) & (y == 1)),
                ]:
                    sample = f[mask].sample(
                        n=min(10, int(mask.sum())), random_state=467
                    )
                    sample["error"] = kind
                    error_tables.append(sample)
        for sl, m in masks.items():
            slicesizes.append(
                dict(split=split, slice=sl, n=int(m.sum()), phishing=int(y[m].sum()))
            )
        all_scores[split] = (frame, scores)
        print(
            split,
            [(n, round(average_precision_score(y, s), 6)) for n, s in scores.items()],
            flush=True,
        )
    # Persist evaluation atomically before optional secondary aggregate analyses.
    write(OUT / "final_metrics.json", results)
    pd.DataFrame(results).to_csv(OUT / "final_metrics.csv", index=False)
    write(OUT / "timing.json", timings)
    write(OUT / "slice_sizes.json", slicesizes)
    pd.concat(error_tables).to_csv(OUT / "dev_error_samples.csv", index=False)
    # Paired domain-cluster bootstrap for the preselected neural model vs character TF-IDF.
    frame, scores = all_scores["test"]
    y = frame.y_phishing.to_numpy()
    groups = pd.factorize(frame.domain_group)[0]
    ng = int(groups.max() + 1)
    rng = np.random.default_rng(467)
    a = frozen["selected_neural"]
    b = "char_tfidf_lr"
    diff = []
    for _ in range(300):
        # Every row in a sampled domain receives the same bootstrap multiplicity.
        weights = np.bincount(rng.integers(0, ng, size=ng), minlength=ng)[groups]
        diff.append(
            float(
                average_precision_score(y, scores[a], sample_weight=weights)
                - average_precision_score(y, scores[b], sample_weight=weights)
            )
        )
    write(
        OUT / "bootstrap.json",
        dict(
            model=a,
            reference=b,
            replicates=300,
            unit="domain_group",
            difference=float(
                average_precision_score(y, scores[a])
                - average_precision_score(y, scores[b])
            ),
            percentile_95=np.quantile(diff, [0.025, 0.975]).tolist(),
        ),
    )
    write(
        OUT / "evaluation_manifest.json",
        dict(
            device=device,
            platform=platform.platform(),
            frozen_selection_sha256=sha(OUT / "frozen_selection.json"),
            metric_rows=len(results),
            test_evaluation_completed=True,
            source_hashes={p.name: sha(p) for p in ROOT.glob("*.py")},
        ),
    )


if __name__ == "__main__":
    main()
