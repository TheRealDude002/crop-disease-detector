"""Train and select a classifier head on cached embeddings, calibrate it, and score the locked tests.

Run:  python -m cdd.train <backbone> [--views center,aug0]

Data roles (nothing is used for two jobs):
  PlantVillage train   grouped 5-fold CV (cv_group) -> lab accuracy of each head config; final fit
  PlantDoc  train      field-like selection set: head choice, temperature, abstain threshold
  PlantVillage test    locked; scored once (lab)
  PlantDoc  test       locked; scored once (field) - the number that matters for farmers
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from . import evaluate as ev
from .common import ART, CACHE, DATA, REPORTS

CONFIGS = {
    "linear_wd1e-4": dict(hidden=0, drop=0.0, wd=1e-4, ls=0.0),
    "linear_wd1e-2_ls": dict(hidden=0, drop=0.0, wd=1e-2, ls=0.1),
    "mlp512": dict(hidden=512, drop=0.3, wd=1e-3, ls=0.1),
    "mlp1024_strong": dict(hidden=1024, drop=0.5, wd=1e-2, ls=0.1),
}
EPOCHS = 25
TARGET_FIELD_ACC = 0.80   # accuracy the app should reach on the photos it does answer


class Head(nn.Module):
    """Standardise -> linear or 1-hidden-layer MLP -> logits / T."""

    def __init__(self, dim: int, n: int, hidden: int = 0, drop: float = 0.0):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.register_buffer("T", torch.ones(()))
        self.f = nn.Linear(dim, n) if not hidden else nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, n))

    def forward(self, e):
        return self.f((e - self.mu) / self.sd) / self.T


def fit_head(X: np.ndarray, y: np.ndarray, n: int, cfg: dict, seed: int = 0) -> Head:
    torch.manual_seed(seed)
    X = torch.from_numpy(X.astype(np.float32))
    y = torch.from_numpy(y.astype(np.int64))
    h = Head(X.shape[1], n, cfg["hidden"], cfg["drop"])
    h.mu.copy_(X.mean(0)); h.sd.copy_(X.std(0) + 1e-4)
    opt = torch.optim.AdamW(h.f.parameters(), lr=2e-3, weight_decay=cfg["wd"])
    steps = EPOCHS * -(-len(X) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["ls"])
    g = torch.Generator().manual_seed(seed)
    h.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(X), generator=g).split(256):
            opt.zero_grad()
            loss_fn(h(X[idx]), y[idx]).backward()
            opt.step(); sched.step()
    return h.eval()


@torch.inference_mode()
def logits(h: Head, X: np.ndarray) -> np.ndarray:
    return h(torch.from_numpy(X.astype(np.float32))).numpy()


def load(backbone: str, views: list[str]):
    d = CACHE / "emb" / backbone
    man = pd.read_csv(DATA / "manifest.csv")
    pdm = pd.read_csv(DATA / "plantdoc_manifest.csv")
    tr, te = man[man.split == "train"].reset_index(drop=True), man[man.split == "test"].reset_index(drop=True)
    Xtr = {v: np.load(d / f"train_{v}.npy") for v in views}
    Xte, Xpd = np.load(d / "test_center.npy"), np.load(d / "plantdoc_center.npy")
    assert all(len(a) == len(tr) for a in Xtr.values()) and len(Xte) == len(te) and len(Xpd) == len(pdm)
    return tr, te, pdm, Xtr, Xte, Xpd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("backbone")
    ap.add_argument("--views", default="center,aug0")
    a = ap.parse_args(argv)
    views = a.views.split(",")
    t0 = time.time()
    tr, te, pdm, Xtr, Xte, Xpd = load(a.backbone, views)
    classes = sorted(tr.label.unique())
    cid = {c: i for i, c in enumerate(classes)}
    ytr, yte = tr.label.map(cid).to_numpy(), te.label.map(cid).to_numpy()
    fmask = pdm.label.notna().to_numpy()
    yfield = np.full(len(pdm), -1); yfield[fmask] = pdm.label[fmask].map(cid).to_numpy()
    sel = fmask & (pdm.split == "pd_train").to_numpy()      # field selection set
    lock = fmask & (pdm.split == "pd_test").to_numpy()      # locked field test
    stack = lambda rows: np.concatenate([Xtr[v][rows] for v in views])

    # ---------------- grouped CV over head configs
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(skf.split(np.zeros(len(tr)), ytr, groups=tr.cv_group))
    cv_rows, oof_store = [], {}
    for name, cfg in CONFIGS.items():
        oof = np.zeros((len(tr), len(classes)), np.float32)
        field = np.zeros((sel.sum(), len(classes)))
        for k, (i_tr, i_va) in enumerate(folds):
            h = fit_head(stack(i_tr), np.tile(ytr[i_tr], len(views)), len(classes), cfg, seed=k)
            oof[i_va] = logits(h, Xtr["center"][i_va])
            field += ev.softmax(logits(h, Xpd[sel])) / len(folds)
        p = ev.softmax(oof)
        row = dict(config=name, cv_acc=(p.argmax(1) == ytr).mean(), cv_macro_f1=ev.macro_f1(ytr, p.argmax(1)),
                   cv_nll=ev.nll(p, ytr), field_sel_acc=(field.argmax(1) == yfield[sel]).mean(),
                   field_sel_acc_crop_known=(ev.restrict_to_crop(field, yfield[sel], classes).argmax(1) == yfield[sel]).mean())
        cv_rows.append({k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in row.items()})
        oof_store[name] = oof
        print(cv_rows[-1], f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    cv = pd.DataFrame(cv_rows)
    REPORTS.mkdir(exist_ok=True)
    cv.to_csv(REPORTS / "cv.csv", index=False)

    # choose by field selection accuracy among configs within 1 pt of the best lab CV accuracy
    ok = cv[cv.cv_acc >= cv.cv_acc.max() - 0.01]
    best = ok.sort_values(["field_sel_acc", "cv_acc"], ascending=False).config.iloc[0]
    cfg = CONFIGS[best]
    print(f"selected head: {best}")

    # ---------------- final fit on all PlantVillage train
    h = fit_head(stack(np.arange(len(tr))), np.tile(ytr, len(views)), len(classes), cfg, seed=0)
    L_te, L_pd = logits(h, Xte), logits(h, Xpd)

    # temperature on field selection set (deployment domain); lab temperature reported for contrast
    T_field = ev.fit_temperature(L_pd[sel], yfield[sel])
    T_lab = ev.fit_temperature(oof_store[best], ytr)
    p_sel = ev.softmax(L_pd[sel] / T_field)
    p_sel_crop = ev.restrict_to_crop(p_sel, yfield[sel], classes)
    thr = ev.threshold_for_accuracy(p_sel, yfield[sel], TARGET_FIELD_ACC)
    thr_crop = ev.threshold_for_accuracy(p_sel_crop, yfield[sel], TARGET_FIELD_ACC)

    # ---------------- locked tests: scored exactly once, here
    acc = lambda y, p: float((p.argmax(1) == y).mean())
    top3 = lambda y, p: float((np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean())
    p_te = ev.softmax(L_te / T_field)
    p_te_lab = ev.softmax(L_te / T_lab)
    yl = yfield[lock]
    p_pd = ev.softmax(L_pd[lock] / T_field)
    p_pd_crop = ev.restrict_to_crop(p_pd, yl, classes)
    grp = te.leaf_group.to_numpy()
    og = te.official_group.to_numpy()
    metrics = {
        "backbone": a.backbone, "views": views, "head": best, "head_config": cfg,
        "temperature_field": round(T_field, 4), "temperature_lab": round(T_lab, 4),
        "plantvillage_test": {
            "n": int(len(yte)), "n_leaves": int(te.leaf_group.nunique()),
            "accuracy": ev.bootstrap(acc, yte, p_te, groups=grp),
            "macro_f1": ev.bootstrap(lambda y, p: ev.macro_f1(y, p.argmax(1)), yte, p_te, groups=grp, n=300),
            "accuracy_leaves_in_official_map": round(acc(yte[og], p_te[og]), 4),
            "accuracy_leaves_not_in_map": round(acc(yte[~og], p_te[~og]), 4),
            "ece_field_T": round(ev.ece(p_te, yte), 4), "ece_lab_T": round(ev.ece(p_te_lab, yte), 4),
            "nll_lab_T": round(ev.nll(p_te_lab, yte), 4),
        },
        "plantdoc_test": {
            "n": int(lock.sum()), "n_classes_present": int(len(np.unique(yl))),
            "accuracy": ev.bootstrap(acc, yl, p_pd),
            "top3_accuracy": ev.bootstrap(top3, yl, p_pd),
            "accuracy_crop_known": ev.bootstrap(acc, yl, p_pd_crop),
            "macro_f1": round(ev.macro_f1(yl, p_pd.argmax(1)), 4),
            "ece": round(ev.ece(p_pd, yl), 4),
            "chance_accuracy_crop_known": round(float(np.mean([1 / sum(c.split("___")[0] == classes[t].split("___")[0] for c in classes) for t in yl])), 4),
            "selective_all_classes": ev.at_threshold(p_pd, yl, thr),
            "selective_crop_known": ev.at_threshold(p_pd_crop, yl, thr_crop),
        },
        "plantdoc_selection_set": {
            "n": int(sel.sum()),
            "accuracy": round(acc(yfield[sel], p_sel), 4),
            "accuracy_crop_known": round(acc(yfield[sel], p_sel_crop), 4),
            "selective_all_classes": ev.at_threshold(p_sel, yfield[sel], thr),
            "selective_crop_known": ev.at_threshold(p_sel_crop, yfield[sel], thr_crop),
        },
        "abstain_target_accuracy": TARGET_FIELD_ACC,
        "cv": cv_rows,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ev.per_class(yte, p_te.argmax(1), classes).to_csv(REPORTS / "per_class_plantvillage.csv", index=False)
    ev.per_class(yl, p_pd.argmax(1), classes).to_csv(REPORTS / "per_class_plantdoc.csv", index=False)
    ev.confusion_pairs(yte, p_te.argmax(1), classes).to_csv(REPORTS / "confusions_plantvillage.csv", index=False)
    ev.confusion_pairs(yl, p_pd.argmax(1), classes).to_csv(REPORTS / "confusions_plantdoc.csv", index=False)
    ev.plot_reliability({"PlantVillage test (lab T)": (p_te_lab, yte), "PlantDoc test (field T)": (p_pd, yl),
                         "PlantDoc test, crop known": (p_pd_crop, yl)}, REPORTS / "reliability.png")
    ev.plot_selective({"PlantVillage test": (p_te, yte), "PlantDoc test": (p_pd, yl),
                       "PlantDoc test, crop known": (p_pd_crop, yl)}, REPORTS / "selective.png", thr=thr)

    # ---------------- artifacts for export / app
    ART.mkdir(exist_ok=True)
    h.T.fill_(T_field)
    torch.save(h.state_dict(), ART / "head.pt")
    (ART / "meta.json").write_text(json.dumps({
        "backbone": a.backbone, "classes": classes, "head": best, "head_config": cfg,
        "embed_dim": int(Xte.shape[1]), "temperature": T_field,
        "abstain_threshold": thr, "abstain_threshold_crop_known": thr_crop,
        "abstain_target_accuracy": TARGET_FIELD_ACC,
    }, indent=2))
    print(json.dumps({k: metrics[k] for k in ("plantvillage_test", "plantdoc_test")}, indent=2))
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
