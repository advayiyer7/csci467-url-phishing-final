"""Scheme-free character baseline and paired split-protocol comparison; no original test use."""

from pathlib import Path
import json, time, hashlib
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from shared_features import make_features
from neural import strip_scheme
from evaluation import select_thresholds, metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def text_pipe(c):
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=30000,
            min_df=3,
            sublinear_tf=True,
            lowercase=False,
        ),
        LogisticRegression(
            C=c, solver="lbfgs", max_iter=5000, tol=1e-8, random_state=467
        ),
    )


def main():
    data = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    data = data[data.split != "test"].reset_index(drop=True)
    train = data[data.split == "train"]
    dev = data[data.split == "dev"]
    tu = train.canonical_url.map(strip_scheme)
    du = dev.canonical_url.map(strip_scheme)
    records = []
    best = None
    with threadpool_limits(limits=1):
        for c in [0.1, 1]:
            model = text_pipe(c)
            start = time.perf_counter()
            model.fit(tu, train.y_phishing)
            scores = model.predict_proba(du)[:, 1]
            ap = float(average_precision_score(dev.y_phishing, scores))
            records.append(
                dict(C=c, dev_ap=ap, fit_seconds=time.perf_counter() - start)
            )
            if best is None or ap > best[0]:
                best = (ap, model, scores, c)
        joblib.dump(best[1], OUT / "char_no_scheme.joblib")
        np.save(OUT / "char_no_scheme_dev.npy", best[2])
        write(
            OUT / "char_no_scheme_selection.json",
            dict(
                C=best[3],
                dev_ap=best[0],
                thresholds=select_thresholds(dev.y_phishing.to_numpy(), best[2]),
                search=records,
            ),
        )
        print("CHAR NO SCHEME", records, flush=True)
        # Compare split protocols on train+dev only; the original test stays excluded.
        ids = np.arange(len(data))
        y = data.y_phishing.to_numpy()
        rt, rv = train_test_split(ids, test_size=0.25, stratify=y, random_state=467)
        gt, gv = next(
            StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=467).split(
                ids, y, data.domain_group
            )
        )
        out = []
        for label, (tr, va) in [("row_random", (rt, rv)), ("domain_group", (gt, gv))]:
            a = data.iloc[tr]
            b = data.iloc[va]
            overlap = set(a.domain_group) & set(b.domain_group)
            np.savez_compressed(
                OUT / f"comparison_{label}_ids.npz",
                train=a.record_id.to_numpy(dtype=str),
                dev=b.record_id.to_numpy(dtype=str),
            )
            xt = make_features(a.canonical_url)
            xv = make_features(b.canonical_url)
            for name, model, xx, vv in [
                (
                    "lr",
                    make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=100, max_iter=5000, tol=1e-8, random_state=467
                        ),
                    ),
                    xt,
                    xv,
                ),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        n_jobs=6,
                        random_state=467,
                    ),
                    xt,
                    xv,
                ),
                ("char_tfidf_lr", text_pipe(1), a.canonical_url, b.canonical_url),
            ]:
                start = time.perf_counter()
                model.fit(xx, a.y_phishing)
                scores = model.predict_proba(vv)[:, 1]
                r = dict(
                    protocol=label,
                    model=name,
                    train_n=len(a),
                    dev_n=len(b),
                    overlap_groups=len(overlap),
                    dev_rows_with_seen_group=int(b.domain_group.isin(overlap).sum()),
                    dev_phishing=int(b.y_phishing.sum()),
                    dev_ap=float(average_precision_score(b.y_phishing, scores)),
                    seconds=time.perf_counter() - start,
                )
                out.append(r)
                print("SPLIT", r, flush=True)
        write(OUT / "split_comparison.json", out)


if __name__ == "__main__":
    main()
