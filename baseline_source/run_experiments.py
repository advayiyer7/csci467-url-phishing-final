"""Reproduce Advay's URL-only midterm experiments; never score the test split."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings
from urllib.parse import urlsplit

os.environ.setdefault("MPLBACKEND", "Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parent
HANDOFF = ROOT / "Rishi_Midterm_Handoff"
sys.path.insert(0, str(HANDOFF))
from shared_features import make_features
from evaluation import metrics, select_thresholds, align_predictions, markdown_table

SEED = 467
GRID = [0.01, 0.1, 1, 10, 100]
EXPECTED_FEATURES = [
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "digit_ratio",
    "punctuation_ratio",
    "dot_count",
    "hyphen_count",
    "subdomain_count",
    "percent_encoded_count",
    "is_ip_host",
    "is_https",
]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_validate():
    data = pd.read_csv(HANDOFF / "data/url_only_with_splits.csv.gz")
    audit = json.loads((HANDOFF / "data/dataset_audit.json").read_text())
    assert (
        len(data) == 234689
        and data.record_id.is_unique
        and data.canonical_url.is_unique
    )
    assert not data.isna().any().any()
    assert set(data.split) == {"train", "dev", "test"} and set(data.y_phishing) == {
        0,
        1,
    }
    assert data.groupby("domain_group").split.nunique().max() == 1
    checks = {}
    expected = {
        "train": (140813, 80909, 59904),
        "dev": (46938, 26970, 19968),
        "test": (46938, 26970, 19968),
    }
    for split, counts in expected.items():
        rows = data[data.split == split]
        actual = (
            len(rows),
            int((rows.y_phishing == 0).sum()),
            int(rows.y_phishing.sum()),
        )
        assert actual == counts
        assert len(rows) == audit["splits"][split]["rows"]
        assert rows.domain_group.nunique() == audit["splits"][split]["domain_groups"]
        checks[split] = dict(zip(["n", "legitimate", "phishing"], actual))
        checks[split]["domain_groups"] = int(rows.domain_group.nunique())
    # Discard test here. No test feature extraction, prediction, slice analysis or error inspection.
    train = data[data.split == "train"].reset_index(drop=True).copy()
    dev = data[data.split == "dev"].reset_index(drop=True).copy()
    assert (
        audit["label_mapping"]
        == "y_phishing = 1 - original label; 1 = phishing, 0 = legitimate"
    )
    for split, frame in [("train", train), ("dev", dev)]:
        scheme = frame.canonical_url.map(lambda u: urlsplit(u).scheme)
        assert set(scheme) == {"http", "https"}
        assert (scheme[frame.y_phishing == 0] == "https").all()
        assert (
            int(((scheme == "https") & (frame.y_phishing == 1)).sum())
            == audit["splits"][split]["https_phishing"]
        )
    return train, dev, checks


def fit_search(name, train_x, dev_x, train_y, dev_y, grid, text=False):
    records, best = [], None
    for c in grid:
        if text:
            transform = (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    max_features=30000,
                    min_df=3,
                    sublinear_tf=True,
                    lowercase=False,
                    dtype=np.float64,
                ),
            )
        else:
            transform = ("scaler", StandardScaler())
        pipe = Pipeline(
            [
                transform,
                (
                    "lr",
                    LogisticRegression(
                        C=c,
                        solver="lbfgs",
                        class_weight=None,
                        random_state=SEED,
                        max_iter=5000,
                        tol=1e-8,
                    ),
                ),
            ]
        )
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(train_x, train_y)
        elapsed = time.perf_counter() - start
        warning_text = [str(w.message) for w in caught]
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        assert converged, f"{name} C={c} failed convergence: {warning_text}"
        assert list(pipe.classes_) == [0, 1]
        if not text:
            scaler = pipe.named_steps["scaler"]
            assert scaler.n_samples_seen_ == len(train_y)
            np.testing.assert_allclose(
                scaler.mean_, train_x.mean(axis=0), rtol=1e-12, atol=1e-12
            )
            assert list(scaler.feature_names_in_) == list(train_x.columns)
        scores = pipe.predict_proba(dev_x)[:, 1]
        ap = float(average_precision_score(dev_y, scores))
        records.append(
            dict(
                model=name,
                C=c,
                solver="lbfgs",
                penalty="l2",
                class_weight="None",
                tol=1e-8,
                max_iter=5000,
                n_iter=int(pipe.named_steps["lr"].n_iter_[0]),
                converged=converged,
                warnings="; ".join(warning_text),
                fit_seconds=elapsed,
                dev_average_precision=ap,
                seed=SEED,
            )
        )
        print(
            f"{name}: C={c:g}, AP={ap:.8f}, fit={elapsed:.2f}s, converged={converged}",
            flush=True,
        )
        if best is None or ap > best[0]:
            best = (ap, c, pipe, scores)
    return best, records


def measure_predict(pipe, x):
    pipe.predict_proba(x)  # warm-up
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        pipe.predict_proba(x)
        elapsed.append(time.perf_counter() - start)
    median = float(np.median(elapsed))
    return dict(
        batch_size=len(x),
        repeats=5,
        batch_seconds=elapsed,
        median_batch_seconds=median,
        microseconds_per_url=median / len(x) * 1e6,
        scope="Pipeline predict_proba on full dev batch, warm-up excluded; numerical features precomputed; text includes TF-IDF transform; one BLAS thread; no disk I/O",
    )


def plots(out, y, scores, thresholds, masks):
    folder = out / "plots"
    folder.mkdir(exist_ok=True)
    for slice_name, mask in masks.items():
        fig, ax = plt.subplots(figsize=(7.2, 5))
        for name, s in scores.items():
            p, r, _ = precision_recall_curve(y[mask], s[mask])
            ap = average_precision_score(y[mask], s[mask])
            ax.step(r, p, where="post", label=f"{name} (AP={ap:.4f})", linewidth=1.5)
        ax.set(
            xlabel="Phishing recall",
            ylabel="Phishing precision",
            ylim=(-0.02, 1.02),
            xlim=(-0.02, 1.02),
            title=f"Development: {slice_name} (n={int(mask.sum()):,})",
        )
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(folder / f"pr_{slice_name}.{ext}", dpi=180)
        plt.close(fig)
    for name, s in scores.items():
        policies = thresholds[name]
        fig, axes = plt.subplots(
            1, len(policies), figsize=(5 * len(policies), 4.2), squeeze=False
        )
        for ax, (policy, threshold) in zip(axes[0], policies.items()):
            ConfusionMatrixDisplay.from_predictions(
                y,
                s >= threshold,
                display_labels=["Legitimate", "Phishing"],
                labels=[0, 1],
                ax=ax,
                colorbar=False,
                values_format="d",
                cmap="Blues",
            )
            ax.set_title(f"{name}: {policy}\nDevelopment, threshold={threshold:.6g}")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(folder / f"confusion_{name}.{ext}", dpi=180)
        plt.close(fig)


def error_analysis(out, dev, xdev, scores, thresholds):
    y = dev.y_phishing.to_numpy()
    pred = scores["lr"] >= thresholds["lr"]["f1"]
    alt = scores["lr_no_scheme"] >= thresholds["lr_no_scheme"]["f1"]
    rows = dev[["record_id", "url", "canonical_url", "y_phishing"]].copy()
    rows["phishing_score"] = scores["lr"]
    rows["threshold"] = thresholds["lr"]["f1"]
    rows["predicted_label"] = pred.astype(int)
    rows["no_scheme_score"] = scores["lr_no_scheme"]
    rows["no_scheme_threshold"] = thresholds["lr_no_scheme"]["f1"]
    rows["no_scheme_predicted_label"] = alt.astype(int)
    rows["no_scheme_corrects_error"] = alt == y
    for col in xdev:
        rows[col] = xdev[col]
    groups = {"false_positive": (y == 0) & pred, "false_negative": (y == 1) & ~pred}
    summary, sampled = {}, []
    for kind, mask in groups.items():
        errors = rows.loc[mask].copy()
        errors["error_type"] = kind
        sampled.append(errors.sample(n=min(20, len(errors)), random_state=SEED))
        summary[kind] = dict(
            n=len(errors),
            https=int(errors.is_https.sum()),
            ip_hosts=int(errors.is_ip_host.sum()),
            encoded=int((errors.percent_encoded_count > 0).sum()),
            nonroot_path=int(
                errors.canonical_url.map(
                    lambda u: urlsplit(u).path not in ["", "/"]
                ).sum()
            ),
            url_length_median=(
                float(errors.url_length.median()) if len(errors) else None
            ),
            url_length_min=int(errors.url_length.min()) if len(errors) else None,
            url_length_max=int(errors.url_length.max()) if len(errors) else None,
            no_scheme_corrects=int(errors.no_scheme_corrects_error.sum()),
        )
    pd.concat(sampled).to_csv(
        out / "error_samples.csv", index=False, float_format="%.17g"
    )
    for label, mask in [("legitimate", y == 0), ("phishing", y == 1)]:
        summary[label + "_reference"] = dict(
            n=int(mask.sum()),
            url_length_median=float(xdev.loc[mask, "url_length"].median()),
            host_length_median=float(xdev.loc[mask, "host_length"].median()),
        )
    summary["paired_predictions"] = dict(
        both_wrong=int(((pred != y) & (alt != y)).sum()),
        main_wrong_ablation_correct=int(((pred != y) & (alt == y)).sum()),
        main_correct_ablation_wrong=int(((pred == y) & (alt != y)).sum()),
    )
    write_json(out / "error_summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--with-text",
        action="store_true",
        help="Optional char 3-5 gram TF-IDF LR, C=0.1,1",
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    if not args.with_text:
        # Prevent stale optional results being mistaken for this run's results.
        for relative in [
            "char_tfidf_lr_dev_scores.csv",
            "models/char_tfidf_lr.joblib",
            "plots/confusion_char_tfidf_lr.png",
            "plots/confusion_char_tfidf_lr.pdf",
        ]:
            (out / relative).unlink(missing_ok=True)
    started = time.perf_counter()
    train, dev, checks = load_and_validate()
    print(
        "Split integrity verified; test discarded before feature extraction.",
        flush=True,
    )
    yt, yd = train.y_phishing.to_numpy(), dev.y_phishing.to_numpy()
    tuning, scores, thresholds, models, timing, features, chosen = (
        [],
        {},
        {},
        {},
        {},
        {},
        {},
    )
    dev_parts = dev.canonical_url.map(urlsplit)
    https = dev_parts.map(lambda p: p.scheme == "https").to_numpy()
    root = dev_parts.map(lambda p: p.path in ["", "/"]).to_numpy()
    masks = {
        "full_dev": np.ones(len(dev), dtype=bool),
        "https": https,
        "https_root": https & root,
    }
    with threadpool_limits(limits=1):
        for name, removed in [("lr", False), ("lr_no_scheme", True)]:
            start = time.perf_counter()
            xt = make_features(train.canonical_url, remove_scheme=removed)
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            xd = make_features(dev.canonical_url, remove_scheme=removed)
            dev_seconds = time.perf_counter() - start
            expected = EXPECTED_FEATURES[:-1] if removed else EXPECTED_FEATURES
            assert list(xt) == list(xd) == expected
            assert np.isfinite(xt.to_numpy()).all() and np.isfinite(xd.to_numpy()).all()
            if removed:
                for frame, original in [(train, xt), (dev, xd)]:
                    flipped = frame.canonical_url.map(
                        lambda u: (
                            ("http://" + u[8:])
                            if u.startswith("https://")
                            else ("https://" + u[7:])
                        )
                    )
                    pd.testing.assert_frame_equal(
                        original, make_features(flipped, remove_scheme=True)
                    )
                print(
                    "Scheme-removal invariance verified for every train/dev URL.",
                    flush=True,
                )
            else:
                main_xd = xd
            best, records = fit_search(name, xt, xd, yt, yd, GRID)
            _, c, pipe, score = best
            tuning.extend(records)
            scores[name] = score
            models[name] = pipe
            chosen[name] = dict(
                C=c, representation="shared numerical", remove_scheme=removed
            )
            features[name] = list(xt)
            thresholds[name] = select_thresholds(yd, score)
            timing[name] = measure_predict(pipe, xd)
            timing[name]["feature_extraction_train_seconds"] = train_seconds
            timing[name]["feature_extraction_dev_seconds"] = dev_seconds
            joblib.dump(pipe, out / "models" / f"{name}.joblib")
            np.testing.assert_array_equal(
                joblib.load(out / "models" / f"{name}.joblib").predict_proba(xd)[:, 1],
                score,
            )
            pd.DataFrame(
                {
                    "feature": list(xt),
                    "standardized_coefficient": pipe.named_steps["lr"].coef_[0],
                    "training_mean": pipe.named_steps["scaler"].mean_,
                    "training_scale": pipe.named_steps["scaler"].scale_,
                }
            ).to_csv(out / f"{name}_coefficients.csv", index=False)
        if args.with_text:
            best, records = fit_search(
                "char_tfidf_lr",
                train.canonical_url,
                dev.canonical_url,
                yt,
                yd,
                [0.1, 1],
                text=True,
            )
            _, c, pipe, score = best
            name = "char_tfidf_lr"
            tuning.extend(records)
            scores[name] = score
            models[name] = pipe
            chosen[name] = dict(
                C=c,
                representation="character TF-IDF",
                ngram_range=[3, 5],
                max_features=30000,
                min_df=3,
                sublinear_tf=True,
                lowercase=False,
                learned_vocabulary_size=len(pipe.named_steps["tfidf"].vocabulary_),
            )
            thresholds[name] = select_thresholds(yd, score)
            timing[name] = measure_predict(pipe, dev.canonical_url)
            joblib.dump(pipe, out / "models" / f"{name}.joblib")
            np.testing.assert_array_equal(
                joblib.load(out / "models" / f"{name}.joblib").predict_proba(
                    dev.canonical_url
                )[:, 1],
                score,
            )
    majority = int(np.bincount(yt).argmax())
    baseline_calls = {
        "majority": lambda: np.full(len(dev), majority, dtype=float),
        "http_rule": lambda: dev.canonical_url.map(
            lambda u: float(urlsplit(u).scheme == "http")
        ).to_numpy(),
        "nonroot_diagnostic": lambda: dev.canonical_url.map(
            lambda u: float(urlsplit(u).path not in ["", "/"])
        ).to_numpy(),
    }
    for name, call in baseline_calls.items():
        scores[name] = call()
        thresholds[name] = {"fixed_rule": 0.5}
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            call()
            elapsed.append(time.perf_counter() - start)
        timing[name] = dict(
            batch_size=len(dev),
            repeats=5,
            batch_seconds=elapsed,
            median_batch_seconds=float(np.median(elapsed)),
            microseconds_per_url=float(np.median(elapsed)) / len(dev) * 1e6,
            scope="Full dev batch, includes URL parsing for URL rules; no disk I/O",
        )
    result = []
    for name, score in scores.items():
        frame = pd.DataFrame(
            dict(record_id=dev.record_id, y_phishing=yd, phishing_score=score)
        )
        path = out / f"{name}_dev_scores.csv"
        frame.to_csv(path, index=False, float_format="%.17g")
        loaded = pd.read_csv(path, float_precision="round_trip")
        aligned = align_predictions(loaded, dev)
        np.testing.assert_array_equal(aligned.phishing_score, score)
        for slice_name, mask in masks.items():
            for policy, threshold in thresholds[name].items():
                result.append(
                    dict(
                        model=name,
                        slice=slice_name,
                        operating_point=policy,
                        **metrics(yd[mask], score[mask], threshold),
                    )
                )
    table = pd.DataFrame(result)
    table.to_csv(out / "metrics.csv", index=False, float_format="%.17g")
    write_json(out / "metrics.json", result)
    (out / "metrics.md").write_text(
        "# Development results\n\n"
        + markdown_table(table)
        + "\n\nUndefined ratios are null in JSON and blank in CSV. AP is null if a slice has no positives.\n"
    )
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)
    write_json(out / "thresholds.json", thresholds)
    write_json(out / "selected_models.json", chosen)
    write_json(out / "feature_schema.json", features)
    write_json(out / "timing.json", timing)
    error_analysis(out, dev, main_xd, scores, thresholds)
    plots(out, yd, scores, thresholds, masks)
    source_paths = list(ROOT.glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    manifest = dict(
        seed=SEED,
        python=sys.version,
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        logical_cpu_count=os.cpu_count(),
        packages={
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "tldextract",
                "matplotlib",
                "joblib",
                "threadpoolctl",
            ]
        },
        threadpool_libraries=threadpool_info(),
        blas_threads_during_training_and_timing=1,
        dataset_sha256=sha(HANDOFF / "data/url_only_with_splits.csv.gz"),
        shared_features_sha256=sha(HANDOFF / "shared_features.py"),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
        splits=checks,
        test_evaluated=False,
        label_direction="1 = phishing; verified against audit, original raw labels not included",
        validations=[
            "canonical uniqueness",
            "record uniqueness",
            "no nulls",
            "domain disjoint",
            "class counts match",
            "train-only scaler fit",
            "finite features",
            "feature order",
            "all train/dev scheme flips invariant under ablation",
            "convergence",
            "threshold counts agree with actual predictions",
            "prediction CSV round trip and ID/label alignment",
            "saved model score parity",
        ],
        command=sys.argv,
        with_text=args.with_text,
        elapsed_seconds=time.perf_counter() - started,
    )
    write_json(out / "manifest.json", manifest)
    (out / "requirements-lock.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    if (ROOT / "render_reports.py").exists():
        subprocess.run(
            [sys.executable, str(ROOT / "render_reports.py"), "--output-dir", str(out)],
            check=True,
        )
    subprocess.run(
        [sys.executable, str(ROOT / "verify_artifacts.py"), "--output-dir", str(out)],
        check=True,
    )
    print(
        "\n"
        + markdown_table(
            table[table.slice == "full_dev"][
                [
                    "model",
                    "operating_point",
                    "average_precision",
                    "precision",
                    "recall",
                    "f1",
                    "fpr",
                ]
            ]
        ),
        flush=True,
    )
    print(f"Finished in {time.perf_counter()-started:.1f}s. Outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
