"""Development-only model search. Test rows are never encoded or scored here."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
from pathlib import Path
import argparse, hashlib, json, time, copy, platform
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from neural import (
    URLCNN,
    seed_all,
    strip_scheme,
    vocabulary,
    encode,
    predict,
    train_epoch,
)
from shared_features import make_features
from evaluation import select_thresholds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sanity-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(6)
    device = (
        ("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print("DEVICE", device, flush=True)
    data = pd.read_csv(ROOT / "data/url_only_with_splits.csv.gz")
    assert data.groupby("domain_group").split.nunique().max() == 1
    train = data[data.split == "train"].reset_index(drop=True)
    dev = data[data.split == "dev"].reset_index(drop=True)
    del data
    y = train.y_phishing.to_numpy()
    dy = dev.y_phishing.to_numpy()
    caches = {}
    for removed in [False, True]:
        urls = train.canonical_url.map(strip_scheme) if removed else train.canonical_url
        du = dev.canonical_url.map(strip_scheme) if removed else dev.canonical_url
        vocab = vocabulary(urls)
        scaler = StandardScaler().fit(
            make_features(train.canonical_url, remove_scheme=removed)
        )
        xt = scaler.transform(
            make_features(train.canonical_url, remove_scheme=removed)
        ).astype("float32")
        xd = scaler.transform(
            make_features(dev.canonical_url, remove_scheme=removed)
        ).astype("float32")
        assert scaler.n_samples_seen_ == len(train)
        for length in [256, 512]:
            caches[(removed, length)] = (
                encode(urls, vocab, length),
                encode(du, vocab, length),
                xt,
                xd,
                vocab,
                scaler,
            )
    # Check padding invariance and gradient learning on a tiny stratified training sample.
    seed_all(467)
    x, dx, xt, xd, vocab, scaler = caches[(False, 256)]
    model = URLCNN(len(vocab) + 2, 12).to(device)
    model.eval()
    a = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]], device=device)
    n = torch.zeros((1, 12), device=device)
    with torch.no_grad():
        torch.testing.assert_close(
            model(a, n),
            model(torch.nn.functional.pad(a, (0, 24)), n),
            rtol=1e-5,
            atol=1e-6,
        )
    ids = np.r_[np.flatnonzero(y == 0)[:64], np.flatnonzero(y == 1)[:64]]
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    rng = np.random.default_rng(467)
    for _ in range(120):
        losses.append(train_epoch(model, x[ids], xt[ids], y[ids], opt, device, rng))
    score = predict(model, x[ids], xt[ids], device)
    acc = float(((score >= 0.5) == y[ids]).mean())
    assert acc >= 0.98, (acc, losses[-1])
    write(
        OUT / "neural_sanity.json",
        dict(
            padding_invariance=True,
            tiny_train_accuracy=acc,
            initial_loss=losses[0],
            final_loss=losses[-1],
            n=128,
            steps=120,
            device=device,
        ),
    )
    print("SANITY", acc, flush=True)
    if args.sanity_only:
        return
    stats = []
    for removed in [False, True]:
        u = train.canonical_url.map(strip_scheme) if removed else train.canonical_url
        for length in [256, 512]:
            stats.append(
                dict(
                    scheme_removed=removed,
                    length=length,
                    train_truncated=int((u.str.len() > length).sum()),
                    train_n=len(u),
                    dev_truncated=int(
                        (
                            (
                                dev.canonical_url.map(strip_scheme)
                                if removed
                                else dev.canonical_url
                            ).str.len()
                            > length
                        ).sum()
                    ),
                )
            )
    write(OUT / "truncation.json", stats)

    def run(kind, length, lr, seed, removed=False):
        name = f"{kind}_L{length}_lr{lr}_s{seed}" + ("_no_scheme" if removed else "")
        ckpt = OUT / (name + ".pt")
        summary = OUT / (name + ".json")
        scorefile = OUT / (name + "_dev.npy")
        # Resume only completed fits; the summary is written after reload checks.
        if summary.exists():
            return json.loads(summary.read_text()), np.load(scorefile)
        x, dx, xt, xd, vocab, scaler = caches[(removed, length)]
        seed_all(seed)
        model = URLCNN(len(vocab) + 2, xt.shape[1] if kind == "hybrid" else 0).to(
            device
        )
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        best = -1
        stale = 0
        history = []
        start = time.perf_counter()
        for epoch in range(1, 11):
            t = time.perf_counter()
            loss = train_epoch(model, x, xt, y, opt, device, rng)
            scores = predict(model, dx, xd, device)
            ap = float(average_precision_score(dy, scores))
            history.append(
                dict(epoch=epoch, loss=loss, dev_ap=ap, seconds=time.perf_counter() - t)
            )
            print(
                name,
                "epoch",
                epoch,
                "loss",
                round(loss, 5),
                "AP",
                round(ap, 7),
                "sec",
                round(history[-1]["seconds"], 1),
                flush=True,
            )
            # Save the best development epoch, not necessarily the final epoch.
            if ap > best:
                best = ap
                stale = 0
                best_epoch = epoch
                state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_scores = scores.copy()
            else:
                stale += 1
            if stale >= 2:
                break
        config = dict(
            name=name,
            kind=kind,
            length=length,
            lr=lr,
            seed=seed,
            removed=removed,
            numeric_dim=xt.shape[1] if kind == "hybrid" else 0,
        )
        torch.save(
            dict(
                config=config,
                state=state,
                vocab=vocab,
                mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),
            ),
            ckpt,
        )
        model.load_state_dict(state)
        parity = predict(model, dx[:100], xd[:100], device)
        np.testing.assert_allclose(parity, best_scores[:100], rtol=1e-5, atol=1e-6)
        result = dict(
            **config,
            best_epoch=best_epoch,
            dev_ap=best,
            history=history,
            fit_seconds=time.perf_counter() - start,
            parameters=sum(p.numel() for p in model.parameters()),
            device=device,
            checkpoint_sha256=sha(ckpt),
        )
        np.save(scorefile, best_scores)
        write(summary, result)
        return result, best_scores

    chosen = {}
    search = []
    for kind in ["cnn", "hybrid"]:
        candidates = []
        for length in [256, 512]:
            for lr in [0.001, 0.003]:
                r, s = run(kind, length, lr, 467)
                candidates.append(r)
                search.append(r)
        best = max(candidates, key=lambda r: (r["dev_ap"], -r["length"], -r["lr"]))
        for removed in [False, True]:
            members = []
            scores = []
            for seed in [467, 468, 469]:
                r, s = run(kind, best["length"], best["lr"], seed, removed)
                members.append(r)
                scores.append(s)
            name = kind + ("_no_scheme" if removed else "")
            # The three-seed ensemble was fixed in the experiment plan.
            mean = np.mean(scores, axis=0)
            np.save(OUT / (name + "_dev.npy"), mean)
            pd.DataFrame(
                dict(record_id=dev.record_id, y_phishing=dy, phishing_score=mean)
            ).to_csv(
                OUT / (name + "_dev_scores.csv"), index=False, float_format="%.17g"
            )
            chosen[name] = dict(
                members=[r["name"] for r in members],
                member_ap=[r["dev_ap"] for r in members],
                member_best_epoch=[r["best_epoch"] for r in members],
                length=best["length"],
                lr=best["lr"],
                dev_ap=float(average_precision_score(dy, mean)),
                thresholds=select_thresholds(dy, mean),
            )
        write(OUT / "neural_selection.json", chosen)
        write(OUT / "neural_search.json", search)
    write(
        OUT / "training_environment.json",
        dict(
            torch=torch.__version__,
            platform=platform.platform(),
            device=device,
            cpu_threads=torch.get_num_threads(),
            data_sha256=sha(ROOT / "data/url_only_with_splits.csv.gz"),
        ),
    )


if __name__ == "__main__":
    main()
