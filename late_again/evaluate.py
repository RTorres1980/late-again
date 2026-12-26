"""How we judge a model.

The headline is a budget question: if someone can check only k plans, how many of them turn out to be
late? The simple rule gives thousands of plans the same score, so ties matter. We count the expected
number of hits when tied plans are picked at random, which stops file order from flattering anyone.
"""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def hits_at(y, score, k: int) -> float:
    y, score = np.asarray(y, float), np.asarray(score, float)
    k = min(int(k), len(y))
    if k <= 0:
        return 0.0
    cut = np.partition(score, len(score) - k)[len(score) - k]
    above, tied = score > cut, score == cut
    return float(y[above].sum() + y[tied].mean() * (k - above.sum()))


def metrics(y, score, budgets) -> dict:
    y = np.asarray(y)
    out = {"average_precision": float(average_precision_score(y, score)),
           "roc_auc": float(roc_auc_score(y, score)),
           "brier": float(brier_score_loss(y, np.clip(score, 0, 1))),
           "base_rate": float(np.mean(y))}
    for name, k in budgets.items():
        h = hits_at(y, score, k)
        out[f"precision@{name}"] = h / min(k, len(y))
        out[f"recall@{name}"] = h / max(y.sum(), 1)
    return out


def paired_bootstrap(y, a, b, k, rounds=300, seed=7) -> dict:
    """95% interval for (hits of a) - (hits of b) among the top k, resampling plans."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, a, b))
    diffs = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        diffs.append(hits_at(y[i], a[i], k) - hits_at(y[i], b[i], k))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": hits_at(y, a, k) - hits_at(y, b, k), "low": float(lo), "high": float(hi)}


def calibration(y, score, bins=10) -> list[dict]:
    """Predicted against actual, in equal-sized groups from lowest to highest score."""
    order = np.argsort(score, kind="stable")
    rows = []
    for part in np.array_split(order, bins):
        rows.append({"predicted": float(np.mean(np.asarray(score)[part])),
                     "actual": float(np.mean(np.asarray(y)[part])), "plans": int(len(part))})
    return rows
