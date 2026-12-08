"""Rishi's six-configuration RF search and separately tuned scheme ablation."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from threadpoolctl import threadpool_limits
from run_experiments import (
    ROOT,
    HANDOFF,
    SEED,
    EXPECTED_FEATURES,
    load_and_validate,
    make_features,
    write_json,
    sha,
    plots,
    measure_predict,
)
from evaluation import align_predictions, select_thresholds, metrics, markdown_table
from urllib.parse import urlsplit


def search(name, xt, xd, yt, yd, out):
    best, records = None, []
    for depth in [10, 20, None]:
        for leaf in [5, 1]:
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=SEED,
                n_jobs=-1,
                class_weight=None,
                criterion="gini",
                max_features="sqrt",
                bootstrap=True,
            )
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(xt, yt)
            elapsed = time.perf_counter() - start
            assert list(model.classes_) == [0, 1]
            assert list(model.feature_names_in_) == list(xt)
            assert len(model.estimators_) == 200
            # Parallel training; fixed tree summation order for score/threshold reproducibility.
            model.set_params(n_jobs=1)
            score = model.predict_proba(xd)[:, 1]
            ap = float(average_precision_score(yd, score))
            record = dict(
                model=name,
                max_depth="None" if depth is None else depth,
                min_samples_leaf=leaf,
                n_estimators=200,
                max_features="sqrt",
                class_weight="None",
                criterion="gini",
                bootstrap=True,
                seed=SEED,
                fit_n_jobs=-1,
                predict_n_jobs=1,
                fit_seconds=elapsed,
                dev_average_precision=ap,
                fit_completed=True,
                warnings="; ".join(str(w.message) for w in caught),
                total_nodes=sum(t.tree_.node_count for t in model.estimators_),
            )
            records.append(record)
            pd.DataFrame(records).to_csv(out / f"{name}_tuning.csv", index=False)
            print(
                f"{name}: depth={depth}, leaf={leaf}, AP={ap:.8f}, fit={elapsed:.2f}s",
                flush=True,
            )
            if best is None or ap > best[0]:
                best = ap, model, score, record
    return best, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "lr_dev_scores.csv").exists():
        raise FileNotFoundError(
            "Run run_team.py to produce both portions, or run_experiments.py before run_rf.py."
        )
    (out / "models").mkdir(exist_ok=True)
    start = time.perf_counter()
    train, dev, checks = load_and_validate()
    yt, yd = train.y_phishing.to_numpy(), dev.y_phishing.to_numpy()
    scores, thresholds, chosen, timing, schemas = {}, {}, {}, {}, {}
    for name, removed in [("rf", False), ("rf_no_scheme", True)]:
        t = time.perf_counter()
        xt = make_features(train.canonical_url, remove_scheme=removed)
        train_seconds = time.perf_counter() - t
        t = time.perf_counter()
        xd = make_features(dev.canonical_url, remove_scheme=removed)
        dev_seconds = time.perf_counter() - t
        assert (
            list(xt)
            == list(xd)
            == (EXPECTED_FEATURES[:-1] if removed else EXPECTED_FEATURES)
        )
        assert np.isfinite(xt.to_numpy()).all() and np.isfinite(xd.to_numpy()).all()
        if removed:
            for frame, original in [(train, xt), (dev, xd)]:
                flipped = frame.canonical_url.map(
                    lambda u: (
                        "http://" + u[8:]
                        if u.startswith("https://")
                        else "https://" + u[7:]
                    )
                )
                pd.testing.assert_frame_equal(
                    original, make_features(flipped, remove_scheme=True)
                )
        else:
            main_xd = xd
        with threadpool_limits(limits=1):
            best, records = search(name, xt, xd, yt, yd, out)
            ap, model, score, record = best
            timing[name] = measure_predict(model, xd)
        timing[name].update(
            feature_extraction_train_seconds=train_seconds,
            feature_extraction_dev_seconds=dev_seconds,
            fit_n_jobs=-1,
            predict_n_jobs=1,
            scope="Warm full-dev batch; 5 repeats; unscaled features precomputed; RF prediction n_jobs=1; no disk I/O; training n_jobs=-1",
        )
        chosen[name] = dict(
            max_depth=model.max_depth,
            min_samples_leaf=model.min_samples_leaf,
            n_estimators=200,
            max_features="sqrt",
            class_weight=None,
            criterion="gini",
            bootstrap=True,
            random_state=SEED,
            fit_n_jobs=-1,
            predict_n_jobs=1,
            remove_scheme=removed,
            dev_average_precision=ap,
            fit_seconds=record["fit_seconds"],
            training_rows=len(train),
        )
        scores[name] = score
        thresholds[name] = select_thresholds(yd, score)
        schemas[name] = list(xt)
        joblib.dump(model, out / "models" / f"{name}.joblib", compress=3)
        np.testing.assert_array_equal(
            joblib.load(out / "models" / f"{name}.joblib").predict_proba(xd)[:, 1],
            score,
        )
        pd.DataFrame(
            {"feature": list(xt), "mean_decrease_impurity": model.feature_importances_}
        ).to_csv(out / f"{name}_feature_importance.csv", index=False)
        frame = pd.DataFrame(
            {"record_id": dev.record_id, "y_phishing": yd, "phishing_score": score}
        )
        frame.to_csv(out / f"{name}_dev_scores.csv", index=False, float_format="%.17g")
        aligned = align_predictions(
            pd.read_csv(out / f"{name}_dev_scores.csv", float_precision="round_trip"),
            dev,
        )
        np.testing.assert_array_equal(aligned.phishing_score, score)
    parts = dev.canonical_url.map(urlsplit)
    https = parts.map(lambda u: u.scheme == "https").to_numpy()
    root = parts.map(lambda u: u.path in ["", "/"]).to_numpy()
    masks = {
        "full_dev": np.ones(len(dev), dtype=bool),
        "https": https,
        "https_root": https & root,
    }
    result = [
        dict(
            model=name,
            slice=slice_name,
            operating_point=policy,
            **metrics(yd[mask], s[mask], threshold),
        )
        for name, s in scores.items()
        for slice_name, mask in masks.items()
        for policy, threshold in thresholds[name].items()
    ]
    for m in result:
        mask = masks[m["slice"]]
        pred = scores[m["model"]][mask] >= m["threshold"]
        tn, fp, fn, tp = confusion_matrix(yd[mask], pred, labels=[0, 1]).ravel()
        assert (tn, fp, fn, tp) == tuple(m[k] for k in ["tn", "fp", "fn", "tp"])
        assert np.isclose(
            average_precision_score(yd[mask], scores[m["model"]][mask]),
            m["average_precision"],
            rtol=0,
            atol=1e-14,
        )
        if m["operating_point"] == "fpr_1pct":
            assert fp * 100 <= tn + fp
    write_json(out / "rf_metrics.json", result)
    pd.DataFrame(result).to_csv(
        out / "rf_metrics.csv", index=False, float_format="%.17g"
    )
    (out / "rf_metrics.md").write_text(
        "# RF development results\n\n" + markdown_table(pd.DataFrame(result)) + "\n"
    )
    write_json(out / "rf_thresholds.json", thresholds)
    write_json(out / "rf_selected_models.json", chosen)
    write_json(out / "rf_timing.json", timing)
    write_json(out / "rf_feature_schema.json", schemas)
    pred = scores["rf"] >= thresholds["rf"]["f1"]
    alt = scores["rf_no_scheme"] >= thresholds["rf_no_scheme"]["f1"]
    lr = align_predictions(
        pd.read_csv(out / "lr_dev_scores.csv", float_precision="round_trip"), dev
    )
    lr_t = json.loads((out / "thresholds.json").read_text())["lr"]["f1"]
    lr_pred = lr.phishing_score.to_numpy() >= lr_t
    samples = []
    summary = {}
    for kind, mask in [
        ("false_positive", (yd == 0) & pred),
        ("false_negative", (yd == 1) & ~pred),
    ]:
        rows = dev.loc[mask, ["record_id", "url", "canonical_url", "y_phishing"]].copy()
        rows["error_type"] = kind
        rows["phishing_score"] = scores["rf"][mask]
        rows["threshold"] = thresholds["rf"]["f1"]
        rows["predicted_label"] = pred[mask].astype(int)
        rows["no_scheme_score"] = scores["rf_no_scheme"][mask]
        rows["no_scheme_threshold"] = thresholds["rf_no_scheme"]["f1"]
        rows["no_scheme_predicted_label"] = alt[mask].astype(int)
        rows["no_scheme_corrects_error"] = alt[mask] == yd[mask]
        rows["lr_score"] = lr.phishing_score.to_numpy()[mask]
        rows["lr_threshold"] = lr_t
        rows["lr_predicted_label"] = lr_pred[mask].astype(int)
        rows["lr_corrects_error"] = lr_pred[mask] == yd[mask]
        for col in main_xd:
            rows[col] = main_xd.loc[mask, col]
        samples.append(rows.sample(n=min(20, len(rows)), random_state=SEED))
        summary[kind] = dict(
            n=len(rows),
            https=int(https[mask].sum()),
            root_path=int(root[mask].sum()),
            ip_hosts=int(rows.is_ip_host.sum()),
            encoded=int((rows.percent_encoded_count > 0).sum()),
            url_length_median=float(rows.url_length.median()) if len(rows) else None,
            no_scheme_corrects=int(rows.no_scheme_corrects_error.sum()),
            lr_corrects=int(rows.lr_corrects_error.sum()),
        )
    sampled = pd.concat(samples)
    assert (
        sampled.y_phishing != sampled.predicted_label
    ).all() and sampled.record_id.is_unique
    sampled.to_csv(out / "rf_error_samples.csv", index=False, float_format="%.17g")
    for name, other in [("lr", lr_pred), ("rf_no_scheme", alt)]:
        summary["paired_" + name] = dict(
            both_wrong=int(((pred != yd) & (other != yd)).sum()),
            rf_correct_other_wrong=int(((pred == yd) & (other != yd)).sum()),
            rf_wrong_other_correct=int(((pred != yd) & (other == yd)).sum()),
        )
    write_json(out / "rf_error_summary.json", summary)
    # Integrate genuine RF predictions through the pre-existing strict external-file path.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "integrate_rf.py"),
            str(out / "rf_dev_scores.csv"),
            "--output-dir",
            str(out / "rf_integration"),
        ],
        check=True,
    )
    integrated = json.loads((out / "rf_integration/rf_metrics.json").read_text())
    assert integrated == [m for m in result if m["model"] == "rf"]
    existing = json.loads((out / "metrics.json").read_text())
    comparison = existing + result
    write_json(out / "team_metrics.json", comparison)
    pd.DataFrame(comparison).to_csv(
        out / "team_metrics.csv", index=False, float_format="%.17g"
    )
    (out / "team_metrics.md").write_text(
        "# Team development results\n\n"
        + markdown_table(pd.DataFrame(comparison))
        + "\n"
    )
    plotdir = out / "rf"
    plotdir.mkdir(exist_ok=True)
    plots(plotdir, yd, scores, thresholds, masks)
    for name in ["lr", "lr_no_scheme", "char_tfidf_lr", "http_rule", "majority"]:
        path = out / f"{name}_dev_scores.csv"
        if path.exists():
            scores[name] = align_predictions(
                pd.read_csv(path, float_precision="round_trip"), dev
            ).phishing_score.to_numpy()
            thresholds[name] = json.loads((out / "thresholds.json").read_text())[name]
    teamdir = out / "team"
    teamdir.mkdir(exist_ok=True)
    plots(teamdir, yd, scores, thresholds, masks)
    source = list(ROOT.glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    write_json(
        out / "rf_manifest.json",
        dict(
            seed=SEED,
            test_evaluated=False,
            splits=checks,
            python=sys.version,
            platform=platform.platform(),
            logical_cpu_count=os.cpu_count(),
            packages={
                k: __import__("importlib.metadata", fromlist=["version"]).version(k)
                for k in ["scikit-learn", "numpy", "pandas", "tldextract", "joblib"]
            },
            dataset_sha256=sha(HANDOFF / "data/url_only_with_splits.csv.gz"),
            shared_features_sha256=sha(HANDOFF / "shared_features.py"),
            source_sha256={str(f.relative_to(ROOT)): sha(f) for f in source},
            elapsed_seconds=time.perf_counter() - start,
            selection="Maximum dev AP; exact ties prefer shallower depth then larger minimum leaf. Ablation independently tunes the same six configurations.",
            reproducibility="Tree training parallel; predict_n_jobs=1 fixes floating-point tree summation order.",
            checks=[
                "split integrity",
                "finite features and fixed order",
                "train-only fit",
                "all train/dev scheme flips invariant",
                "200 fitted trees per candidate",
                "saved model exact score parity",
                "CSV exact score parity",
                "ID and label alignment",
                "threshold confusion consistency",
                "low FPR constraint",
                "real RF integration matches",
                "error sample alignment",
            ],
        ),
    )
    if (ROOT / "render_rf_reports.py").exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "render_rf_reports.py"),
                "--output-dir",
                str(out),
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "verify_rf_artifacts.py"),
            "--output-dir",
            str(out),
        ],
        check=True,
    )
    print(
        markdown_table(pd.DataFrame(result)[lambda d: d["slice"] == "full_dev"]),
        flush=True,
    )
    print(f"RF pipeline completed in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
