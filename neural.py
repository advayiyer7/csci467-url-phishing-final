"""Train-only character encoding and compact URL CNN with optional numerical context."""

import random, time
import numpy as np
import torch
from torch import nn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def strip_scheme(url):
    return url.split("://", 1)[1] if "://" in url else url


def vocabulary(urls):
    # Reserve 0 for padding and 1 for characters not seen in training.
    return {c: i + 2 for i, c in enumerate(sorted(set("".join(urls))))}


def encode(urls, vocab, length):
    x = np.zeros((len(urls), length), dtype=np.int32)
    for i, u in enumerate(urls):
        values = [vocab.get(c, 1) for c in u[:length]]
        x[i, : len(values)] = values
    return x


class URLCNN(nn.Module):
    def __init__(self, vocab_size, numeric_dim=0):
        super().__init__()
        self.numeric_dim = numeric_dim
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(16, 32, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(96 + numeric_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, numeric):
        mask = x.ne(0).unsqueeze(1)
        # Mask explicitly: padding must not affect predictions or pooled features.
        z = self.embedding(x).masked_fill(~mask.transpose(1, 2), 0).transpose(1, 2)
        pooled = [
            torch.relu(conv(z)).masked_fill(~mask, -1e4).amax(dim=2)
            for conv in self.convs
        ]
        z = torch.cat(pooled + ([numeric] if self.numeric_dim else []), dim=1)
        return self.head(z).squeeze(1)


def batches(x, batch=512, rng=None):
    lengths = (x != 0).sum(axis=1)
    order = np.arange(len(x)) if rng is None else rng.permutation(len(x))
    groups = []
    # Sort within shuffled pools to reduce padding without fixing training order.
    for start in range(0, len(order), 8192):
        pool = order[start : start + 8192]
        pool = pool[np.argsort(lengths[pool], kind="stable")]
        groups.extend([pool[i : i + batch] for i in range(0, len(pool), batch)])
    if rng is not None:
        rng.shuffle(groups)
    for ids in groups:
        yield ids, max(7, int(lengths[ids].max()))


@torch.inference_mode()
def predict(model, x, numeric, device):
    model.eval()
    scores = np.empty(len(x), dtype=np.float64)
    for ids, width in batches(x):
        a = torch.as_tensor(x[ids, :width], dtype=torch.long, device=device)
        b = torch.as_tensor(numeric[ids], dtype=torch.float32, device=device)
        # Restore input order after the length-bucketed batches.
        scores[ids] = torch.sigmoid(model(a, b)).cpu().numpy()
    return scores


def train_epoch(model, x, numeric, y, optimizer, device, rng):
    model.train()
    total = 0
    for ids, width in batches(x, rng=rng):
        a = torch.as_tensor(x[ids, :width], dtype=torch.long, device=device)
        b = torch.as_tensor(numeric[ids], dtype=torch.float32, device=device)
        target = torch.as_tensor(y[ids], dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(a, b), target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        # Keep PAD at zero even if a backend updates the embedding row.
        with torch.no_grad():
            model.embedding.weight[0].zero_()
        total += loss.item() * len(ids)
    return total / len(x)
