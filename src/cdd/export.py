"""Fuse backbone + head (+ temperature + softmax) into one ONNX graph and verify it against torch.

Run:  python -m cdd.export
Input  'image': float32 [N, 3, 224, 224] in [0, 1] (normalisation is inside the graph)
Output 'probs': float32 [N, n_classes], calibrated with the field temperature
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import ART, DATA, load_image, to_input
from .features import Embedder
from .train import Head


class Fused(nn.Module):
    def __init__(self, emb: Embedder, head: Head):
        super().__init__()
        self.emb, self.head = emb, head

    def forward(self, image):
        return torch.softmax(self.head(self.emb(image)), dim=1)


def build() -> tuple[Fused, dict]:
    meta = json.loads((ART / "meta.json").read_text())
    cfg = meta["head_config"]
    head = Head(meta["embed_dim"], len(meta["classes"]), cfg["hidden"], cfg["drop"])
    head.load_state_dict(torch.load(ART / "head.pt", map_location="cpu"))
    return Fused(Embedder(meta["backbone"]).eval(), head.eval()).eval(), meta


def main() -> None:
    import onnxruntime as ort

    model, meta = build()
    out = ART / "model.onnx"
    torch.onnx.export(model, (torch.rand(1, 3, 224, 224),), str(out), dynamo=False, opset_version=17,
                      input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}})

    # parity check on real images: PlantVillage test + PlantDoc test
    man = pd.read_csv(DATA / "manifest.csv")
    pdm = pd.read_csv(DATA / "plantdoc_manifest.csv")
    refs = man[man.split == "test"].sample(16, random_state=0).path.tolist() + \
        pdm[pdm.split == "pd_test"].sample(16, random_state=0).path.tolist()
    x = np.concatenate([to_input(load_image(r)) for r in refs])
    with torch.inference_mode():
        p_t = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    p_o = sess.run(None, {"image": x})[0]
    diff = float(np.abs(p_t - p_o).max())
    agree = float((p_t.argmax(1) == p_o.argmax(1)).mean())
    sess.run(None, {"image": x[:1]})
    t = time.time()
    for i in range(10):
        sess.run(None, {"image": x[i:i + 1]})
    ms = (time.time() - t) / 10 * 1000
    meta.update(onnx_max_abs_diff=diff, onnx_top1_agreement=agree, onnx_cpu_ms_per_image=round(ms, 1),
                onnx_mb=round(out.stat().st_size / 2**20, 1))
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} ({meta['onnx_mb']} MB)  max|diff|={diff:.2e}  top1 agree={agree:.3f}  {ms:.0f} ms/img")
    assert diff < 1e-3 and agree == 1.0, "ONNX output does not match torch"


if __name__ == "__main__":
    sys.exit(main())
