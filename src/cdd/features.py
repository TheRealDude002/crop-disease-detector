"""Frozen pretrained backbones: the embedder module, view generation, cached extraction, pilot.

Run:
  python -m cdd.features pilot                  # compare backbones on a small grouped subset
  python -m cdd.features extract <backbone> [--views center,aug0]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageEnhance
from torch import nn

from .common import CACHE, CROP, DATA, REPORTS, center_crop, load_image, resize_short


# name -> timm kwargs. Chosen to span the CPU cost range; all have 224-px pretrained weights.
CANDIDATES = {
    "mobilenetv3_large_100.ra_in1k": {},
    "efficientnet_b0.ra_in1k": {},
    "mobilenetv4_conv_medium.e500_r256_in1k": {},
    "vit_small_patch14_dinov2.lvd142m": {"img_size": CROP},
}


class Embedder(nn.Module):
    """[0,1] NCHW image -> pooled embedding. Normalisation is inside, so ONNX takes raw pixels."""

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.name = name
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0, **CANDIDATES.get(name, {}))
        cfg = timm.data.resolve_model_data_config(self.net)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    @property
    def dim(self) -> int:
        return self.net.num_features


def make_view(im: Image.Image, view: str, seed: int) -> Image.Image:
    """'center': deterministic eval view. 'augK': seeded field-like augmentation (crop, flip,
    rotation, lighting, blur) so the head sees something closer to phone photos."""
    im = resize_short(im)
    if view == "center":
        return center_crop(im)
    rng = random.Random(seed * 7919 + int(view[3:] or 0) * 104729)
    w, h = im.size
    scale = rng.uniform(0.45, 1.0)
    side = int(min(w, h) * scale ** 0.5)
    x0, y0 = rng.randint(0, w - side), rng.randint(0, h - side)
    im = im.crop((x0, y0, x0 + side, y0 + side))
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    im = im.rotate(rng.uniform(-30, 30), resample=Image.BILINEAR, fillcolor=tuple(rng.randint(40, 200) for _ in range(3)))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.6, 1.4))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.7, 1.3))
    return im.resize((CROP, CROP), Image.BILINEAR)


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, view, offset=0):
        self.paths, self.view, self.offset = list(paths), view, offset

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = make_view(load_image(self.paths[i]), self.view, self.offset + i)
        return torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)


@torch.inference_mode()
def embed(model: Embedder, paths, view="center", batch=None, log_every=0, offset=0) -> np.ndarray:
    dev = next(model.parameters()).device
    gpu = dev.type == "cuda"
    batch = batch or (128 if gpu else 32)
    dl = torch.utils.data.DataLoader(_DS(paths, view, offset), batch_size=batch,
                                     num_workers=2 if gpu else 0, pin_memory=gpu)
    out, t0, n = [], time.time(), 0
    for x in dl:
        out.append(model(x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)).float().cpu().numpy())
        n += len(x)
        if log_every and n % log_every < batch:
            r = n / (time.time() - t0)
            print(f"    {n}/{len(paths)}  {r:.1f} img/s  eta {(len(paths)-n)/r/60:.0f} min", flush=True)
    return np.concatenate(out).astype(np.float16)


def load_model(name: str) -> Embedder:
    m = Embedder(name).eval()
    if torch.cuda.is_available():  # e.g. Colab; the 2-core laptop stays on CPU
        m = m.cuda()
    return m.to(memory_format=torch.channels_last)


def extract(name: str, paths: list[str], tag: str, view: str, chunk=2048) -> np.ndarray:
    """Chunked + resumable: a crash or reboot loses at most one chunk."""
    d = CACHE / "emb" / name / f"{tag}_{view}"
    d.mkdir(parents=True, exist_ok=True)
    final = d.parent / f"{tag}_{view}.npy"
    if final.exists():
        return np.load(final)
    model = None
    parts = []
    for k in range(0, len(paths), chunk):
        p = d / f"part_{k // chunk:04d}.npy"
        if not p.exists():
            model = model or load_model(name)
            print(f"  [{tag}/{view}] chunk {k // chunk + 1}/{-(-len(paths) // chunk)}", flush=True)
            # seed offset k keeps each image's augmentation tied to its global index
            np.save(p, embed(model, paths[k:k + chunk], view, offset=k))
        parts.append(np.load(p))
    arr = np.concatenate(parts)
    np.save(final, arr)
    for p in d.glob("part_*.npy"):  # disk is tight; the concatenated file is the record
        p.unlink()
    d.rmdir()
    return arr


# ---------------------------------------------------------------- pilot
def pilot(per_class=40, seed=0) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    man = pd.read_csv(DATA / "manifest.csv")
    tr = man[man.split == "train"]
    # one image per leaf first, so the subset covers many distinct leaves
    sub = (tr.sample(frac=1, random_state=seed).drop_duplicates("leaf_group")
             .groupby("label", group_keys=False).head(per_class))
    gss = GroupShuffleSplit(1, test_size=0.3, random_state=seed)
    a, b = next(gss.split(sub, groups=sub.cv_group))
    s_tr, s_ho = sub.iloc[a], sub.iloc[b]

    pd_man = pd.read_csv(DATA / "plantdoc_manifest.csv")
    field = pd_man[(pd_man.split == "pd_train") & pd_man.label.notna()]  # PlantDoc test stays locked

    out = REPORTS / "pilot.csv"
    REPORTS.mkdir(exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["backbone"] for r in rows}
    for name in CANDIDATES:
        if name in done:  # resumable: each backbone is saved as soon as it is scored
            continue
        print(f"== {name}", flush=True)
        m = load_model(name)
        x = torch.rand(16, 3, CROP, CROP).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            m(x)
            t = time.time(); m(x); m(x)
        ms = (time.time() - t) / 32 * 1000
        e_tr = embed(m, s_tr.path.tolist())
        e_ho = embed(m, s_ho.path.tolist())
        e_f = embed(m, field.path.tolist())
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        clf.fit(e_tr.astype(np.float32), s_tr.label)
        rows.append(dict(backbone=name, dim=m.dim, ms_per_img=round(ms, 1),
                         params_m=round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                         lab_acc=round(clf.score(e_ho.astype(np.float32), s_ho.label), 4),
                         field_acc=round(clf.score(e_f.astype(np.float32), field.label), 4),
                         n_train=len(s_tr), n_lab=len(s_ho), n_field=len(field)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        del m, e_tr, e_ho, e_f
        import gc; gc.collect()
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def extract_all(name: str, views: list[str]) -> None:
    man = pd.read_csv(DATA / "manifest.csv")
    pd_man = pd.read_csv(DATA / "plantdoc_manifest.csv")
    tr, te = man[man.split == "train"], man[man.split == "test"]
    t0 = time.time()
    # centre views first, so a complete (train/test/field) set exists before optional augmented views
    extract(name, tr.path.tolist(), "train", "center")
    extract(name, te.path.tolist(), "test", "center")
    extract(name, pd_man.path.tolist(), "plantdoc", "center")
    for v in views:
        if v != "center":
            extract(name, tr.path.tolist(), "train", v)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("pilot")
    e = sp.add_parser("extract")
    e.add_argument("backbone")
    e.add_argument("--views", default="center,aug0")
    a = ap.parse_args(argv)
    if a.cmd == "pilot":
        pilot()
    else:
        extract_all(a.backbone, a.views.split(","))


if __name__ == "__main__":
    sys.exit(main())
