"""Metrics with honest uncertainty: bootstrap CIs (cluster bootstrap by leaf where leaves repeat),
calibration (ECE + reliability), selective prediction, per-class report, confusion pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def macro_f1(y: np.ndarray, pred: np.ndarray, labels=None) -> float:
    from sklearn.metrics import f1_score
    labels = np.unique(y) if labels is None else labels
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """1-D search on NLL; robust and dependency-free."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    losses = [nll(softmax(logits / t), y) for t in grid]
    t0 = grid[int(np.argmin(losses))]
    fine = np.linspace(t0 * 0.9, t0 * 1.1, 201)
    return float(fine[int(np.argmin([nll(softmax(logits / t), y) for t in fine]))])


def bootstrap(fn, y, p, groups=None, n=1000, seed=0):
    """Point estimate + 95% percentile CI. With groups, resample whole groups (leaves), because
    images of one leaf are not independent evidence."""
    rng = np.random.default_rng(seed)
    point = fn(y, p)
    if groups is None:
        idx_sets = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    else:
        codes, uniq = pd.factorize(groups)
        members = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_list()
        idx_sets = [np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]
    vals = np.array([fn(y[i], p[i]) for i in idx_sets])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def selective_curve(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    conf = p.max(1)
    correct = p.argmax(1) == y
    order = np.argsort(-conf)
    c, k = correct[order], np.arange(1, len(y) + 1)
    return pd.DataFrame({"threshold": conf[order], "coverage": k / len(y), "accuracy": np.cumsum(c) / k})


def threshold_for_accuracy(p, y, target: float, min_cov: float = 0.0) -> float:
    """Lowest confidence threshold whose accepted set reaches `target` accuracy."""
    cur = selective_curve(p, y)
    ok = cur[(cur.accuracy >= target) & (cur.coverage >= min_cov)]
    return float(ok.threshold.iloc[-1]) if len(ok) else float(cur.threshold.iloc[0])


def at_threshold(p, y, thr) -> dict:
    keep = p.max(1) >= thr
    return {"threshold": round(float(thr), 4), "coverage": round(float(keep.mean()), 4),
            "accuracy_on_accepted": round(float((p.argmax(1)[keep] == y[keep]).mean()) if keep.any() else float("nan"), 4)}


def per_class(y, pred, classes) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support
    labels = np.arange(len(classes))
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    df = pd.DataFrame({"class": classes, "precision": pr, "recall": rc, "f1": f1, "support": sup})
    return df[df.support > 0].round(4)


def confusion_pairs(y, pred, classes, top=15) -> pd.DataFrame:
    m = y != pred
    s = pd.Series(list(zip(np.array(classes)[y[m]], np.array(classes)[pred[m]]))).value_counts().head(top)
    return pd.DataFrame([(a, b, n) for (a, b), n in s.items()], columns=["true", "predicted", "count"])


def crop_mask(classes) -> tuple[np.ndarray, list[str]]:
    crops = sorted({c.split("___")[0] for c in classes})
    M = np.array([[c.split("___")[0] == k for c in classes] for k in crops])
    return M, crops


def restrict_to_crop(p: np.ndarray, y: np.ndarray, classes) -> np.ndarray:
    """Simulate the app's 'I know my crop' mode: zero out other crops' classes and renormalise."""
    M, crops = crop_mask(classes)
    idx = {k: i for i, k in enumerate(crops)}
    rows = M[[idx[classes[t].split("___")[0]] for t in y]]
    q = p * rows
    return q / q.sum(1, keepdims=True)


# ------------------------------------------------------------------ plots
def plot_reliability(sets: dict, path, bins=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=130)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect")
    for name, (p, y) in sets.items():
        conf, ok = p.max(1), p.argmax(1) == y
        edges = np.linspace(0, 1, bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean()); ys.append(ok[m].mean())
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, label=f"{name} (ECE {ece(p, y):.3f})")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title("Reliability")
    ax.legend(fontsize=7.5, frameon=False); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_selective(sets: dict, path, thr=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=130)
    for name, (p, y) in sets.items():
        cur = selective_curve(p, y)
        line, = ax.plot(cur.coverage, cur.accuracy, lw=1.6, label=name)
        if thr is not None:
            r = at_threshold(p, y, thr)
            ax.plot([r["coverage"]], [r["accuracy_on_accepted"]], "o", color=line.get_color(), ms=5)
    ax.set_xlabel("coverage (share of photos answered)"); ax.set_ylabel("accuracy on answered")
    ax.set_title("Selective prediction" + (f" (dot = app threshold {thr:.2f})" if thr else ""), fontsize=9)
    ax.set_ylim(0, 1.01); ax.legend(fontsize=7.5, frameon=False); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
