"""Paths, class list and image preprocessing shared by training, export and the app."""
from __future__ import annotations

import threading
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = ROOT / "cache"          # embeddings (large, git-ignored)
ART = ROOT / "artifacts"        # final model files (committed)
REPORTS = ROOT / "reports"

SHORT = 256   # resize shorter side to this ...
CROP = 224    # ... then take the centre crop of this size

# PlantDoc folder name (lower-cased, spaces/underscores normalised) -> PlantVillage class.
# PlantDoc classes with no PlantVillage counterpart are absent and are excluded from field metrics.
PLANTDOC_TO_PV = {
    "apple scab leaf": "Apple___Apple_scab",
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell pepper leaf": "Pepper,_bell___healthy",
    "bell pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "peach leaf": "Peach___healthy",
    "potato leaf": "Potato___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def norm_plantdoc(name: str) -> str:
    return " ".join(name.replace("_", " ").lower().split())


def open_rgb(src) -> Image.Image:
    """Open a path or raw bytes as RGB, honouring EXIF rotation (phone photos)."""
    im = Image.open(BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def resize_short(im: Image.Image, short: int = SHORT) -> Image.Image:
    w, h = im.size
    s = short / min(w, h)
    return im.resize((max(short, round(w * s)), max(short, round(h * s))), Image.BILINEAR)


def center_crop(im: Image.Image, size: int = CROP) -> Image.Image:
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return im.crop((left, top, left + size, top + size))


PV_ZIP = DATA / "raw" / "plantvillage.zip"
_local = threading.local()


def load_image(ref: str) -> Image.Image:
    """'pv:<entry>' reads straight from the PlantVillage zip (its images are already 256 px, so a
    resized copy would only cost ~1 GB of disk); anything else is a path relative to data/."""
    if ref.startswith("pv:"):
        z = getattr(_local, "z", None)
        if z is None:
            z = _local.z = zipfile.ZipFile(PV_ZIP)
        return open_rgb(z.read(ref[3:]))
    return open_rgb(DATA / ref)


def to_input(im: Image.Image) -> np.ndarray:
    """PIL -> float32 NCHW in [0, 1]. Mean/std normalisation lives inside the model graph."""
    arr = np.asarray(center_crop(resize_short(im)), dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None]
