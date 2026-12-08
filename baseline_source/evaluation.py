"""Development evaluation: tied-score boundaries, explicit undefined metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix


def boundaries(y, scores):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Nonempty aligned finite scores required")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be 0/1")
    order = np.argsort(-scores, kind="stable")
    s, labels = scores[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.r_[0, np.cumsum(labels)[ends]]
    fp = np.r_[0, ends + 1 - np.cumsum(labels)[ends]]
    fn, tn = int(y.sum()) - tp, int((y == 0).sum()) - fp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros(len(tp), dtype=float), where=den != 0)
    return pd.DataFrame(
        dict(
            threshold=np.r_[np.nextafter(s[0], np.inf), s[ends]],
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            f1=f1,
        )
    )


def select_thresholds(y, scores):
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection requires both classes")
    b = boundaries(y, scores)
    f = b.sort_values(["f1", "fp", "threshold"], ascending=[False, True, False]).iloc[0]
    low = b[b.fp * 100 <= int((np.asarray(y) == 0).sum())]
    low = low.sort_values(
        ["tp", "fp", "threshold"], ascending=[False, True, False]
    ).iloc[0]
    result = {"f1": float(f.threshold), "fpr_1pct": float(low.threshold)}
    for name, row in [("f1", f), ("fpr_1pct", low)]:
        m = metrics(y, scores, result[name])
        for key in ["tp", "fp", "tn", "fn"]:
            assert m[key] == int(row[key]), (name, key)
    return result


def metrics(y, scores, threshold):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    if len(y):
        tn, fp, fn, tp = [
            int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel()
        ]
    else:
        tn = fp = fn = tp = 0
    ratio = lambda a, b: float(a / b) if b else None
    return dict(
        n=len(y),
        legitimate=tn + fp,
        phishing=tp + fn,
        average_precision=(
            float(average_precision_score(y, scores)) if tp + fn else None
        ),
        threshold=float(threshold),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=ratio(fp, fp + tn),
        accuracy=ratio(tp + tn, len(y)),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def align_predictions(frame, dev):
    """Strict ID join for an external RF file; row order need not match."""
    required = ["record_id", "y_phishing", "phishing_score"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Required columns: {required}")
    if frame[required].isna().any().any() or not frame.record_id.is_unique:
        raise ValueError("Null fields or duplicate record IDs")
    if set(frame.record_id) != set(dev.record_id):
        raise ValueError("Prediction IDs must exactly equal development IDs")
    aligned = frame.set_index("record_id").loc[dev.record_id].reset_index()
    if not np.array_equal(aligned.y_phishing.to_numpy(), dev.y_phishing.to_numpy()):
        raise ValueError("Prediction labels disagree with prepared development labels")
    score = pd.to_numeric(aligned.phishing_score, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Phishing probabilities must be finite and in [0,1]")
    return aligned


def markdown_table(frame):
    def fmt(value):
        if value is None or pd.isna(value):
            return "undefined"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|")

    return "\n".join(
        [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        + [
            "| " + " | ".join(map(fmt, row)) + " |"
            for row in frame.itertuples(index=False, name=None)
        ]
    )
