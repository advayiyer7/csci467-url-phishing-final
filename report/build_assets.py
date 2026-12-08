"""Generate final-report tables/figures from frozen saved evaluation outputs."""

from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from urllib.parse import urlsplit

R = Path(__file__).resolve().parent
O = R.parent / "outputs"
T = R / "tables"
F = R / "figures"
T.mkdir(exist_ok=True)
F.mkdir(exist_ok=True)
m = pd.read_csv(O / "final_metrics.csv")
names = {
    "majority": "Majority",
    "http_rule": "HTTP rule",
    "lr": "Numerical LR",
    "rf": "Random forest",
    "char_tfidf_lr": "Character TF-IDF",
    "cnn": "CNN ensemble",
    "hybrid": "Hybrid ensemble",
    "lr_no_scheme": "Numerical LR, no scheme",
    "rf_no_scheme": "Random forest, no scheme",
    "char_no_scheme": "TF-IDF, no scheme",
    "cnn_no_scheme": "CNN, no scheme",
    "hybrid_no_scheme": "Hybrid, no scheme",
}
order = list(names)


def row(n, split="test", sl="full", op="f1"):
    return m[
        (m.model == n)
        & (m.split == split)
        & (m["slice"] == sl)
        & (
            m.operating_point
            == ("fixed_rule" if n in ["majority", "http_rule"] else op)
        )
    ].iloc[0]


def table(file, body, caption, label, fmt, wide=False):
    env = "table*" if wide else "table"
    (T / file).write_text(
        "\\begin{"
        + env
        + "}[t]\n\\centering\\small\n\\caption{"
        + caption
        + "}\n\\label{tab:"
        + label
        + "}\n\\begin{tabular}{"
        + fmt
        + "}\n\\toprule\n"
        + body
        + "\\bottomrule\n\\end{tabular}\n\\end{"
        + env
        + "}\n"
    )


body = "Model & Dev AP & Test AP & Precision & Recall & F1 & FP & FN & Recall$^{*}$ & FPR$^{*}$ \\\\\n\\midrule\n"
for n in order:
    r = row(n)
    d = row(n, "dev")
    l = row(n, op="fpr_1pct")
    p = "---" if pd.isna(r.precision) else f"{r.precision:.4f}"
    body += f"{names[n]} & {d.average_precision:.5f} & {r.average_precision:.5f} & {p} & {r.recall:.4f} & {r.f1:.4f} & {int(r.fp):,} & {int(r.fn):,} & {l.recall:.4f} & {100*l.fpr:.3f}\\% \\\\\n"
    if n in ["http_rule", "hybrid"]:
        body += "\\midrule\n"
table(
    "results.tex",
    body,
    "Main results. Precision, recall, F1 and error counts use the threshold maximizing development F1. Starred columns use the separate threshold maximizing development recall at FPR $\\leq1\\%$. Rules keep fixed decisions. All test thresholds were frozen beforehand; AP is independent of these thresholds.",
    "results",
    "lrrrrrrrrr",
    True,
)
search = json.loads((O / "neural_search.json").read_text())
body = "Length & Learning rate & CNN AP & Hybrid AP \\\\\n\\midrule\n"
for length in [256, 512]:
    for lr in [0.001, 0.003]:
        v = [
            next(
                r["dev_ap"]
                for r in search
                if r["kind"] == kind and r["length"] == length and r["lr"] == lr
            )
            for kind in ["cnn", "hybrid"]
        ]
        body += f"{length} & {lr} & {v[0]:.6f} & {v[1]:.6f} \\\\\n"
table(
    "search.tex",
    body,
    "Development AP for all eight neural search runs (seed 467), each at its best epoch. Both models select length 512 and learning rate 0.003.",
    "search",
    "rrrr",
)
s = json.loads((O / "neural_selection.json").read_text())
body = "Model & Seed mean $\\pm$ SD & Ensemble AP \\\\\n\\midrule\n"
for n in ["cnn", "hybrid", "cnn_no_scheme", "hybrid_no_scheme"]:
    a = np.array(s[n]["member_ap"])
    body += f'{names[n].replace(" ensemble","")} & {a.mean():.6f} $\\pm$ {a.std(ddof=1):.6f} & {s[n]["dev_ap"]:.6f} \\\\\n'
table(
    "seeds.tex",
    body,
    "Development AP over seeds 467--469. SD describes three fitted models, not uncertainty over datasets. Each ensemble averages their probabilities.",
    "seeds",
    "lrr",
)
body = "Model & HTTPS AP & HTTPS-root AP \\\\\n\\midrule\n"
for n in [
    "lr",
    "rf",
    "char_tfidf_lr",
    "cnn",
    "hybrid",
    "char_no_scheme",
    "cnn_no_scheme",
    "hybrid_no_scheme",
]:
    body += f'{names[n].replace(" ensemble","")} & {row(n,sl="https").average_precision:.5f} & {row(n,sl="https_root").average_precision:.5f} \\\\\n'
table(
    "slices.tex",
    body,
    "Test ranking on HTTPS (37,119 URLs; 10,149 phishing) and HTTPS-root (32,238 URLs; 5,268 phishing). Different class balances limit cross-slice comparisons.",
    "slices",
    "lrr",
)
body = "Model & Random split AP & Group split AP \\\\\n\\midrule\n"
a = json.loads((O / "split_comparison.json").read_text())
for n in ["lr", "rf", "char_tfidf_lr"]:
    v = [
        next(r["dev_ap"] for r in a if r["model"] == n and r["protocol"] == p)
        for p in ["row_random", "domain_group"]
    ]
    body += f"{names[n]} & {v[0]:.5f} & {v[1]:.5f} \\\\\n"
table(
    "split_comparison.tex",
    body,
    "Controlled comparison using only the original train+development pool. Settings are held fixed, but validation examples differ between protocols.",
    "split",
    "lrr",
)
# Test slice plot; thresholds are never recomputed here.
data = pd.read_csv(R.parent / "data/url_only_with_splits.csv.gz")
test = data[data.split == "test"].reset_index(drop=True)
mask = test.canonical_url.map(
    lambda u: urlsplit(u).scheme == "https" and urlsplit(u).path in ("", "/")
).to_numpy()
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)
fig, ax = plt.subplots(figsize=(3.3, 2.25), layout="constrained")
for n, c in [("char_tfidf_lr", "#666666"), ("cnn", "#2467ad"), ("hybrid", "#d36b22")]:
    f = pd.read_csv(O / f"{n}_test_scores.csv")
    p, r, _ = precision_recall_curve(f.y_phishing[mask], f.phishing_score[mask])
    ax.plot(r, p, label=names[n], c=c, lw=1.4)
ax.set(
    xlim=(0.9, 1),
    ylim=(0.75, 1.005),
    xlabel="Phishing recall",
    ylabel="Phishing precision",
)
ax.legend(fontsize=7, loc="lower left")
ax.grid(alpha=0.2)
fig.savefig(F / "root_pr.pdf")
plt.close(fig)
# Exact aggregate checks supporting prose; error analysis is development-only.
dev = data[data.split == "dev"].reset_index(drop=True)
summary = {}
for n in ["cnn", "hybrid", "cnn_no_scheme", "hybrid_no_scheme"]:
    f = pd.read_csv(O / f"{n}_dev_scores.csv")
    r = row(n, "dev")
    pred = f.phishing_score >= r.threshold
    fp = pred & (f.y_phishing == 0)
    fn = ~pred & (f.y_phishing == 1)
    host = dev.canonical_url.map(lambda u: urlsplit(u).hostname or "")
    path = dev.canonical_url.map(lambda u: urlsplit(u).path)
    summary[n] = {
        "fp": int(fp.sum()),
        "fn": int(fn.sum()),
        "fp_xyz": int((fp & host.str.endswith(".xyz")).sum()),
        "fn_https_root": int(
            (
                fn & dev.canonical_url.str.startswith("https://") & path.isin(["", "/"])
            ).sum()
        ),
        "fn_http": int((fn & dev.canonical_url.str.startswith("http://")).sum()),
    }
y = dev.y_phishing.to_numpy()
a = (
    pd.read_csv(O / "hybrid_dev_scores.csv").phishing_score.to_numpy()
    >= row("hybrid", "dev").threshold
)
b = (
    pd.read_csv(O / "char_tfidf_lr_dev_scores.csv").phishing_score.to_numpy()
    >= row("char_tfidf_lr", "dev").threshold
)
summary["paired_dev"] = {
    "hybrid_fixes": int(((b != y) & (a == y)).sum()),
    "hybrid_introduces": int(((b == y) & (a != y)).sum()),
    "both_wrong": int(((a != y) & (b != y)).sum()),
}
summary["sample_n"] = len(pd.read_csv(O / "dev_error_samples.csv"))
(O / "report_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(
    m[
        (m.split == "test")
        & m.model.isin(["char_tfidf_lr", "hybrid"])
        & m["slice"].isin(["long_url", "hyphenated_legitimate", "private_suffix"])
        & (m.operating_point == "f1")
    ][["model", "slice", "average_precision", "recall", "fpr", "fp", "fn"]].to_string(
        index=False
    )
)
print(
    [
        (r["kind"], r["parameters"])
        for r in search
        if r["length"] == 512 and r["lr"] == 0.003
    ]
)
