"""Build a leakage-safe manifest for PlantVillage.

Run:  python -m cdd.prepare
Output: data/manifest.csv, one row per image: path, rel, label, crop, disease, leaf_group, split.
`path` is 'pv:<zip entry>', read with common.load_image (no extracted copy is kept).

Grouping (photos of one physical leaf must never be on both sides of a split):
  leaf_group  official leaf-map.json groups, merged across "<name> copy" duplicates (union-find).
              The official map has two flaws found here: copies of one photo sit in different
              groups, and ~25% of images have no group at all.
  cv_group    leaf_group further merged with blocks of 100 consecutive photo numbers per class and
              photographer prefix. Coarser, it recovers 95% of official same-leaf pairs from file
              names alone, so ungrouped photos of one leaf rarely straddle CV folds.
Split: the official train/test lists, minus test images whose leaf_group also occurs in train.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile

import pandas as pd

from .common import DATA, PV_ZIP

RAW = DATA / "raw"


BLOCK = 100


def _key(rel: str) -> str:
    """'raw/color/C/uuid___Mary_HL 9155.JPG' -> 'mary_hl 9155' (the leaf-map key format)."""
    stem = rel.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return stem.split("___", 1)[-1].lower()


def _base(key: str) -> str:
    """Drop duplicate markers: 'jr_hl 9890 copy' -> 'jr_hl 9890'."""
    return re.sub(r"[\s_-]*(copy|\(\d+\))$", "", key).strip()


def _prefix_num(base: str) -> tuple[str, int]:
    m = re.match(r"^(.*\D)(\d+)\D*$", base)
    return (m.group(1).strip(" _"), int(m.group(2))) if m else (base, -1)


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _components(n: int, links: list[list[str]], uf: _UF | None = None) -> tuple[list[str], _UF]:
    """Images are nodes 'i<k>'; every list in `links` joins image k with all its tokens."""
    uf = uf or _UF()
    for k, toks in enumerate(links):
        for t in toks:
            uf.union(f"i{k}", t)
    return [uf.find(f"i{k}") for k in range(n)], uf


def build_manifest() -> pd.DataFrame:
    leaf_map = json.loads((RAW / "leaf_grouping" / "leaf-map.json").read_text())
    train = set((RAW / "splits" / "color_train.txt").read_text().split("\n"))
    test = set((RAW / "splits" / "color_test.txt").read_text().split("\n"))
    rows, missing = [], 0
    with zipfile.ZipFile(PV_ZIP) as z:
        for name in z.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            m = re.search(r"(raw/color/[^/]+/[^/]+)$", name.replace("\\", "/"))
            if not m:
                continue
            rel = m.group(1)
            cls = rel.split("/")[2]
            split = "train" if rel in train else "test" if rel in test else None
            if split is None:
                continue
            key = _key(rel)
            base = _base(key)
            gids = {g.split(":::")[1] for k in {key, base} for g in leaf_map.get(k, []) if g.split(":::")[0] == cls}
            missing += not gids
            pre, num = _prefix_num(base)
            crop, disease = (cls.split("___") + [""])[:2]
            rows.append(dict(path=f"pv:{name}", rel=rel, label=cls, crop=crop, disease=disease,
                             split=split, official_group=bool(gids),
                             _strict=[f"g:{cls}:{g}" for g in gids] + [f"d:{cls}:{base}"],
                             _block=f"b:{cls}:{pre}:{num // BLOCK if num >= 0 else base}"))
    df = pd.DataFrame(rows).sort_values("rel").reset_index(drop=True)
    strict, uf = _components(len(df), df._strict.tolist())
    df["leaf_group"] = pd.factorize(pd.Series(strict))[0]
    cv, _ = _components(len(df), [[b] for b in df._block], uf)  # extends the strict union-find
    df["cv_group"] = pd.factorize(pd.Series(cv))[0]
    df = df.drop(columns=["_strict", "_block"])
    print(f"images={len(df)} classes={df.label.nunique()} without official leaf group={missing}")
    print(f"leaf groups={df.leaf_group.nunique()}  cv groups={df.cv_group.nunique()}")
    return df


def purge_test(df: pd.DataFrame) -> pd.DataFrame:
    """Drop test images that share a leaf group with any train image (flaws in the official split)."""
    tr = set(df.loc[df.split == "train", "leaf_group"])
    bad = (df.split == "test") & df.leaf_group.isin(tr)
    print(f"removed {bad.sum()} test images whose leaf also appears in train")
    return df[~bad].reset_index(drop=True)


def assert_no_leakage(df: pd.DataFrame) -> None:
    tr = set(df.loc[df.split == "train", "leaf_group"])
    te = set(df.loc[df.split == "test", "leaf_group"])
    overlap = tr & te
    assert not overlap, f"LEAK: {len(overlap)} leaf groups appear in both train and test"
    print(f"leakage check passed: {len(tr)} train leaves, {len(te)} test leaves, 0 shared")


def main() -> None:
    df = purge_test(build_manifest())
    assert_no_leakage(df)
    df.to_csv(DATA / "manifest.csv", index=False)
    print(df.groupby("split").size().to_string())
    print("wrote", DATA / "manifest.csv")


if __name__ == "__main__":
    sys.exit(main())
