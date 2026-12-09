"""FastAPI service: upload a leaf photo -> diagnosis, calibrated confidence, guidance, or an honest
"not sure". Runs on CPU with onnxruntime only (no torch).

Local:  uvicorn app.main:app --port 7860
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cdd.common import open_rgb, to_input  # noqa: E402  (shared preprocessing: same as training)

APP = Path(__file__).resolve().parent
ART = Path(os.environ.get("CDD_ARTIFACTS", ROOT / "artifacts"))
MAX_BYTES = 12 * 2**20

app = FastAPI(title="Crop Disease Detector", version="1.0")
app.mount("/static", StaticFiles(directory=APP / "static"), name="static")


MODEL_REPO = os.environ.get("CDD_MODEL_REPO", "TheRealDude002/crop-disease-detector-dinov2s")
MODEL_REV = os.environ.get("CDD_MODEL_REV", "30e8b4238ec9207730914ec4b6f7b8dc84981be4")  # pin to a commit hash for reproducible runs


def ensure_model() -> None:
    """model.onnx is too big for git: fetch it from the Hugging Face model repo if absent."""
    if (ART / "model.onnx").exists():
        return
    from huggingface_hub import hf_hub_download
    ART.mkdir(parents=True, exist_ok=True)
    hf_hub_download(MODEL_REPO, "model.onnx", revision=MODEL_REV, local_dir=ART)


@lru_cache(maxsize=1)
def model():
    import onnxruntime as ort
    ensure_model()
    meta = json.loads((ART / "meta.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("CDD_THREADS", "2"))
    sess = ort.InferenceSession(str(ART / "model.onnx"), so, providers=["CPUExecutionProvider"])
    guide = json.loads((APP / "treatments.json").read_text(encoding="utf-8"))
    return sess, meta, guide


def crop_of(label: str) -> str:
    return label.split("___")[0]


def pretty_crop(c: str) -> str:
    return c.replace("_(maize)", " (maize)").replace("_(including_sour)", "").replace(",_bell", " (bell)").replace("_", " ")


@app.get("/")
def index():
    return FileResponse(APP / "static" / "index.html")


@app.get("/api/health")
def health():
    _, meta, _ = model()
    return {"status": "ok", "backbone": meta["backbone"], "classes": len(meta["classes"])}


@app.get("/api/crops")
def crops():
    _, meta, _ = model()
    cs = sorted({crop_of(c) for c in meta["classes"]})
    return [{"id": c, "name": pretty_crop(c)} for c in cs]


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), crop: str = Form("")):
    """The crop is required: on field photos the 38-way model is right only ~37% of the time and its
    confidence cannot be trusted enough to abstain, while with the crop known it is right ~55% of the
    time and the abstain rule works (see reports/MODEL_CARD.md)."""
    sess, meta, guide = model()
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty upload.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 12 MB).")
    try:
        im = open_rgb(raw)
    except Exception:
        raise HTTPException(400, "That file is not an image we can read. Please upload a JPG or PNG photo.")

    classes = meta["classes"]
    p = sess.run(None, {"image": to_input(im)})[0][0].astype(np.float64)
    known = sorted({crop_of(c) for c in classes})
    if not crop:
        raise HTTPException(400, "Please choose your crop first. Answers are far less reliable without it.")
    if crop not in known:
        raise HTTPException(400, f"Unknown crop '{crop}'.")
    mask = np.array([crop_of(c) == crop for c in classes])
    p = np.where(mask, p, 0.0)
    p = p / p.sum()
    thr = meta["abstain_threshold_crop_known"]

    order = np.argsort(-p)[:3]
    top = [{"label": classes[i], "name": guide[classes[i]]["name"], "crop": pretty_crop(crop_of(classes[i])),
            "probability": round(float(p[i]), 4)} for i in order if p[i] > 0]
    best = classes[order[0]]
    confident = float(p[order[0]]) >= thr
    g = guide[best]
    return {
        "status": "confident" if confident else "uncertain",
        "diagnosis": top[0],
        "alternatives": top[1:],
        "healthy": bool(g.get("healthy", False)),
        "guidance": {k: g.get(k) for k in ("name", "cause", "signs", "actions")},
        "threshold": round(float(thr), 4),
        "crop_given": crop,
        "message": None if confident else (
            "The model is not confident about this photo. Retake it in daylight with one leaf filling the "
            "frame, or show the plant to an extension officer."),
        "disclaimer": guide["_disclaimer"],
    }
