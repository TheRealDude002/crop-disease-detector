"""PlantDoc field photos -> manifest mapped onto PlantVillage classes + small resized copies.

PlantDoc (Singh et al., 2020) is ~2.6k web photos of real leaves in real settings. It is never
trained on. Its 'train' folder is used only for choices (backbone, head, temperature, abstain
threshold); its 'test' folder is the locked field test set, scored once at the end.

Images are fetched one by one and shrunk to 256 px on arrival (the full repo is ~1 GB).

Run:  python -m cdd.plantdoc
Outputs: data/plantdoc_manifest.csv, data/plantdoc256/<split>/<class>/<file>.jpg
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .common import DATA, PLANTDOC_TO_PV, norm_plantdoc, open_rgb, resize_short

REPO = "pratikkayal/PlantDoc-Dataset"
COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"  # pinned for reproducibility
OUT = DATA / "plantdoc256"
UA = {"User-Agent": "cdd-dataset-fetch"}


def _get(url: str, tries: int = 5) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


LISTING = DATA / "raw" / "plantdoc_files.txt"


def list_images() -> list[str]:
    """File list at COMMIT. Cached; made without the rate-limited GitHub API via a blobless clone:
    git clone --filter=blob:none --no-checkout --depth 1 <repo> t && git -C t ls-tree -r --name-only HEAD"""
    if not LISTING.exists():
        tree = json.loads(_get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))
        LISTING.write_text("\n".join(t["path"] for t in tree["tree"] if t["type"] == "blob"), encoding="utf-8")
    paths = LISTING.read_text(encoding="utf-8").splitlines()
    return [p for p in paths if p.split("/")[0] in ("train", "test") and p.count("/") == 2
            and p.lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png", "webp")]


def _fetch(path: str):
    split, cls, fname = path.split("/", 2)
    # web-scraped names hold '?', '%', etc.; keep a safe stem plus a hash so names stay unique
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", fname.rsplit(".", 1)[0])[:60]
    h = hashlib.sha1(path.encode()).hexdigest()[:8]
    dst = OUT / split / re.sub(r"[^A-Za-z0-9._-]+", "_", cls) / f"{stem}_{h}.jpg"
    if not dst.exists():
        try:
            raw = _get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{urllib.parse.quote(path)}")
            im = resize_short(open_rgb(raw))
        except Exception as e:  # a few PlantDoc files are corrupt or not images
            return None, f"{path}: {type(e).__name__}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=90)
    return dict(path=dst.relative_to(DATA).as_posix(), pd_class=cls,
                label=PLANTDOC_TO_PV.get(norm_plantdoc(cls)), split=f"pd_{split}"), None


def main() -> None:
    paths = list_images()
    print(f"{len(paths)} files listed", flush=True)
    rows, errs = [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, (row, err) in enumerate(ex.map(_fetch, paths), 1):
            (rows.append(row) if row else errs.append(err))
            if k % 250 == 0:
                print(f"  {k}/{len(paths)}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("path").sort_values("path")
    df.to_csv(DATA / "plantdoc_manifest.csv", index=False)
    print(f"images={len(df)} failed={len(errs)}", *errs[:10], sep="\n  ")
    um = sorted(df[df.label.isna()].pd_class.unique())
    print("PlantDoc classes with no PlantVillage counterpart (excluded from field metrics):", um)
    print(df[df.label.notna()].groupby("split").size().to_string())


if __name__ == "__main__":
    sys.exit(main())
