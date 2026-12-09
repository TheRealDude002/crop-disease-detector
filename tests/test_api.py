"""API and preprocessing tests. API tests need the exported model (python -m cdd.export)."""
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cdd.common import open_rgb, to_input

ROOT = Path(__file__).resolve().parents[1]
HAVE_MODEL = (ROOT / "artifacts" / "model.onnx").exists()


def jpeg(color=(60, 140, 60), size=(640, 480), exif_orientation=None) -> bytes:
    im = Image.new("RGB", size, color)
    im.paste((150, 90, 40), (size[0] // 3, size[1] // 3, size[0] // 2, size[1] // 2))
    b = BytesIO()
    if exif_orientation:
        ex = Image.Exif(); ex[0x0112] = exif_orientation
        im.save(b, "JPEG", exif=ex)
    else:
        im.save(b, "JPEG")
    return b.getvalue()


def test_to_input_shape_and_range():
    x = to_input(open_rgb(jpeg(size=(1000, 600))))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_exif_rotation_is_applied():
    assert open_rgb(jpeg(size=(640, 480), exif_orientation=6)).size == (480, 640)


@pytest.fixture(scope="module")
def client():
    if not HAVE_MODEL:
        pytest.skip("run `python -m cdd.export` first")
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def real_leaf() -> bytes:
    import pandas as pd
    from cdd.common import DATA, load_image
    m = DATA / "manifest.csv"
    if not m.exists():
        pytest.skip("no data")
    df = pd.read_csv(m)
    row = df[(df.split == "test") & (df.label == "Tomato___Late_blight")].iloc[0]
    b = BytesIO(); load_image(row.path).save(b, "JPEG")
    return b.getvalue()


def test_health_and_crops(client):
    assert client.get("/api/health").json()["classes"] == 38
    crops = client.get("/api/crops").json()
    assert len(crops) == 14 and {"id": "Tomato", "name": "Tomato"} in crops


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Leaf Doctor" in r.text


def test_predict_contract(client):
    r = client.post("/api/predict", files={"file": ("x.jpg", jpeg(), "image/jpeg")}, data={"crop": "Tomato"})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] in ("confident", "uncertain")
    assert 0 <= d["diagnosis"]["probability"] <= 1
    assert d["guidance"]["actions"]
    probs = [d["diagnosis"]["probability"]] + [a["probability"] for a in d["alternatives"]]
    assert probs == sorted(probs, reverse=True)


def test_crop_restriction(client):
    r = client.post("/api/predict", files={"file": ("x.jpg", jpeg(), "image/jpeg")}, data={"crop": "Potato"})
    d = r.json()
    assert d["diagnosis"]["label"].startswith("Potato___")
    assert all(a["label"].startswith("Potato___") for a in d["alternatives"])


def test_real_leaf_is_recognised(client):
    d = client.post("/api/predict", files={"file": ("leaf.jpg", real_leaf(), "image/jpeg")}, data={"crop": "Tomato"}).json()
    assert d["diagnosis"]["label"] == "Tomato___Late_blight"


@pytest.mark.parametrize("payload,crop,code", [(b"", "Tomato", 400), (b"not an image", "Tomato", 400), (None, "Banana", 400), (None, "", 400)])
def test_bad_requests(client, payload, crop, code):
    payload = jpeg() if payload is None else payload
    r = client.post("/api/predict", files={"file": ("x.jpg", payload, "image/jpeg")}, data={"crop": crop})
    assert r.status_code == code


def test_crop_is_required(client):
    r = client.post("/api/predict", files={"file": ("x.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 400 and "crop" in r.json()["detail"].lower()
