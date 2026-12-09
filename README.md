# Crop Disease Detector

Photograph a leaf and get a diagnosis, a confidence you can trust, and treatment guidance. The
app runs on a CPU and can be deployed for free.

> **Status (2026-12-09):** backbone chosen, features extracted, head trained, locked test sets
> scored, model exported to ONNX and verified against PyTorch. Remaining: upload the model to the
> Hugging Face Hub (done), then deploy. See [Roadmap](#roadmap) and the [model card](reports/MODEL_CARD.md).

---

## Why this project is built the way it is

Most PlantVillage models report 97–99% accuracy, but those numbers don't hold up in a real field,
for two reasons:

1. **Leakage.** PlantVillage holds several photos of the *same physical leaf*. A random split
   puts some of them in training and others in test, so the model is partly tested on leaves it
   has already seen.
2. **Lab-to-field shift.** Every PlantVillage photo is a single leaf on a uniform lab background.
   Farmers' photos have soil, hands, other leaves, shadows and blur.

This project is designed to measure both problems honestly, not hide them.

## Evaluation design

| Layer | What it does |
|-------|--------------|
| Leaf-grouped split | Photos of one leaf never appear in both train and test. The official `leaf-map.json` groups are merged across `"… copy"` duplicates (union-find). Test images whose leaf also appears in train are dropped. |
| Grouped stratified 5-fold CV | Model and hyper-parameter selection uses PlantVillage *train* only. A coarser `cv_group` keeps photos without a group from straddling folds. |
| PlantDoc field photos | About 2.6k real-world photos (Singh et al., 2020) mapped onto PlantVillage classes. They are **never trained on**. The PlantDoc *train* folder is used only for choices (backbone, head, temperature, abstain threshold). |
| Locked test sets | The PlantVillage test set (lab) and the PlantDoc test set (field) are each scored **once**, at the end. |
| Bootstrap 95% CIs | Every headline metric has an interval. Leaves repeat within a set, so the bootstrap resamples whole leaves (cluster bootstrap). |
| Calibration | ECE, reliability plots and temperature scaling fitted on field-like data, so that "80% confident" means right about 80% of the time. |
| Selective prediction | Accuracy vs coverage. Below a confidence threshold the app abstains and says "retake the photo / ask an expert". |
| Error analysis | Per-class report and the most-confused class pairs. |

Each data role is used for exactly one job:

| Data | Role |
|------|------|
| PlantVillage train | CV for head choice, then the final fit |
| PlantDoc train | Field-like selection set (backbone, head, temperature, threshold) |
| PlantVillage test | Locked, scored once (lab number) |
| PlantDoc test | Locked, scored once (**field number, the one that matters for farmers**) |

## Approach

The development machine has a 2-core laptop CPU, 8 GB of RAM and no GPU, so full fine-tuning
is out. Instead:

1. **Pilot** several frozen pretrained backbones on a small grouped subset. Each is scored on lab
   accuracy, field accuracy and speed.
2. **Extract** embeddings once for the whole dataset with the winning backbone: a centre crop plus
   one augmented view. The work is saved in chunks and resumes after a crash.
3. **Train heads** (linear / MLP) on the cached embeddings. Each fit takes seconds, so proper CV
   is cheap.
4. **Export** backbone + head + temperature + softmax as a **single ONNX graph** and check it
   against PyTorch.
5. **Serve** it with FastAPI and a mobile-friendly web page. The runtime image has no PyTorch.

## Results

### Backbone pilot (`reports/pilot.csv`)

Trained on 1,003 grouped PlantVillage images. "Lab" is 489 held-out PlantVillage images; "field" is
2,342 PlantDoc *train* images (the PlantDoc test set stays locked).

| Backbone | Params | ms / image (CPU) | Lab acc | Field acc |
|----------|-------:|-----------------:|--------:|----------:|
| **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`) | 21.6 M | 178 | **0.720** | **0.344** |
| EfficientNet-B0 | 4.0 M | 64 | 0.599 | 0.202 |
| MobileNetV3-Large | 4.2 M | 41 | 0.656 | 0.154 |
| MobileNetV4-Conv-M | 8.4 M | 48 | 0.534 | 0.171 |

**DINOv2-small was chosen.** Its field accuracy is 1.7× the next best, and field accuracy is what
farmers will actually see. At 178 ms per image it is still fast enough for a single phone upload.

These are small-subset pilot numbers, used only to rank backbones. They are not the final model's
performance.

### Final model (`reports/metrics.json`, [model card](reports/MODEL_CARD.md))

DINOv2-small embeddings + linear head + temperature scaling. Locked test sets, scored once; 95% CIs
from a leaf-level cluster bootstrap.

| Set | Accuracy | 95% CI |
|-----|---------:|-------:|
| PlantVillage test (lab) | **98.7%** | 98.4-99.0 |
| PlantDoc test (field), 38 classes | **37.3%** | 31.4-43.2 |
| PlantDoc test, top-3 | 67.8% | 61.9-73.7 |
| PlantDoc test, crop known | 55.5% | 49.6-61.9 (chance: 36.0%) |

Lab macro-F1 is 0.983. The deployed temperature is fitted on field-like data: field ECE is 0.084, and lab ECE is 0.326 (0.016 with a lab-fitted temperature), so the model is under-confident on clean lab photos.

**Read the field number, not the lab number.** The gap is large and expected. The abstain rule does
not work across all 38 classes (it accepts 0.4% of field photos, none correct). With the crop
selected it accepts 29% of photos at 83% accuracy, so the app should push users to pick a crop.
Per-class results and confusion pairs are in `reports/`. The PlantDoc test set has only 236 images,
so its intervals are wide.

**Known issue (CV grouping differs between data copies):** the model was trained on Colab, using
PlantVillage `raw/color` from the public GitHub repo and the same split lists and `leaf-map.json`. That
gave the same leaf groups (21,189) and the same split sizes (43,596 train, 10,653 test) as the original
local copy, but a different coarse `cv_group` count (1,392 vs 1,216), probably because file names or
photo numbers differ between the two copies. On the Colab manifest, `Raspberry___healthy` (2 CV groups)
lost all its training images in one CV fold, and `test_grouped_cv_folds_do_not_share_groups` failed
(18 of 19 tests). On the local manifest all 19 tests pass. The cause is not yet traced. It only affects
CV figures for that one fold and does not touch the locked test sets or the leakage check, which passed
on both.

## Repository layout

```
src/cdd/
  common.py     paths, class list, PlantDoc→PlantVillage class map, shared preprocessing
  prepare.py    leakage-safe PlantVillage manifest (leaf grouping, splits)
  plantdoc.py   fetch PlantDoc (pinned commit), shrink to 256 px, map classes
  features.py   backbone pilot + chunked, resumable embedding extraction
  train.py      head selection (grouped CV), calibration, one-time scoring of locked tests
  evaluate.py   bootstrap CIs, ECE/reliability, selective prediction, per-class report
  export.py     fuse backbone+head into one ONNX graph, verify against torch
app/
  main.py         FastAPI service (/api/predict, /api/crops, /api/health)
  static/         mobile-friendly web UI
  treatments.json treatment guidance per disease
tests/            split-leakage tests and API tests
scripts/pipeline.sh  end-to-end run
docs/PLAN.md      design notes
reports/          metrics, plots, model card
```

## Setup

Python 3.10+.

```sh
python -m venv .venv
. .venv/Scripts/activate          # Windows (Git Bash); on Linux/macOS: . .venv/bin/activate
pip install -e ".[app,dev]"
```

### Data

None of the data is committed. Place it like this:

```
data/raw/plantvillage.zip              PlantVillage colour images, zip entries raw/color/<Class>/<file>
data/raw/leaf_grouping/leaf-map.json   official leaf → image grouping
data/raw/splits/color_train.txt        train list (one zip entry per line)
data/raw/splits/color_test.txt         test list
```

The PlantVillage images and `leaf-map.json` come from the
[PlantVillage dataset repository](https://github.com/spMohanty/PlantVillage-Dataset).
The source of the two split lists was not recorded; the leaf-grouping step drops any test image
whose leaf also appears in train, so leakage does not depend on them.
PlantDoc is downloaded automatically by `python -m cdd.plantdoc` from
[pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), pinned to a fixed
commit so results can be reproduced.

## Running the pipeline

```sh
sh scripts/pipeline.sh vit_small_patch14_dinov2.lvd142m
```

or step by step:

```sh
python -m cdd.prepare                      # -> data/manifest.csv
python -m cdd.plantdoc                     # -> data/plantdoc_manifest.csv, data/plantdoc256/
python -m cdd.features pilot               # -> reports/pilot.csv
python -m cdd.features extract vit_small_patch14_dinov2.lvd142m --views center,aug0
python -m cdd.train vit_small_patch14_dinov2.lvd142m --views center,aug0
python -m cdd.export                       # -> artifacts/model.onnx, artifacts/meta.json
python -m pytest -q
```

On the 2-core development laptop, full extraction takes about 5–6 hours (about 10 minutes on a Colab T4). Training takes minutes.
If extraction is interrupted, rerun the same command: finished chunks are skipped.

## Running the app

```sh
uvicorn app.main:app --port 7860
# open http://localhost:7860
```

The page lets the user pick a crop (required: predictions are restricted to it and the crop-known abstain threshold is used) and upload or take a photo.
It returns the top diagnoses with calibrated confidence and treatment guidance. When the model
isn't confident enough, it asks for a better photo instead of guessing.

API:

| Method | Path | |
|--------|------|-|
| GET  | `/api/health` | liveness + model info |
| GET  | `/api/crops`  | supported crops |
| POST | `/api/predict` | multipart `file` (image), required `crop` (400 without it) |

## Getting the model

`model.onnx` (87 MB) is not in git. It is hosted at
[`TheRealDude002/crop-disease-detector-dinov2s`](https://huggingface.co/TheRealDude002/crop-disease-detector-dinov2s)
on the Hugging Face Hub. The app downloads it on first start if `artifacts/model.onnx` is missing
(`CDD_MODEL_REPO`, `CDD_MODEL_REV` override the repo and revision). To rebuild it from scratch, run
`scripts/pipeline.sh`; extraction takes about 10 minutes on a Colab T4 GPU. `artifacts/meta.json`
and `head.pt` are in git.

## Deployment

The `Dockerfile` builds a CPU-only image with ONNX Runtime and no PyTorch. It downloads
`model.onnx` from the Hub at build time and copies `artifacts/meta.json`. It is set up for a
**Hugging Face Space** (Docker SDK, port 7860) and **Render**. Docker Spaces need a Hugging Face PRO
subscription now, so the free route is **Render**: `render.yaml` is a blueprint (Render dashboard,
New, Blueprint, choose this repo). The free plan has 512 MB RAM and sleeps when idle, so the first
request after a pause takes about a minute.

```sh
docker build -t crop-disease-detector .
docker run -p 7860:7860 crop-disease-detector
```

## Roadmap

- [x] Leakage-safe PlantVillage split; PlantDoc field set mapped to PlantVillage classes
- [x] Backbone pilot → DINOv2-small
- [x] Full embedding extraction (Colab T4, 10 min)
- [x] Head selection, calibration, abstain threshold; locked-test scoring with CIs
- [x] ONNX export + verification (max diff 1.3e-6); tests 19/19 locally, 18/19 on the Colab data copy (see Known issue)
- [x] Model card (`reports/MODEL_CARD.md`) and final results in this README
- [x] Upload `model.onnx` to the Hugging Face Hub, revision pinned (`30e8b42`)
- [ ] Deploy (Hugging Face Space / Render)

## Limitations

- Only the 38 PlantVillage classes (14 crops) are covered. A crop or disease outside that list
  will be forced into the nearest class, unless confidence is low enough for the app to abstain.
- Field accuracy will be far below lab accuracy. That is expected, and it is reported, not hidden.
- Treatment guidance is general information, not a substitute for a local agricultural
  extension officer.

## References

- Hughes & Salathé (2015), *An open access repository of images on plant health…* (PlantVillage)
- Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD
- Oquab et al. (2023), *DINOv2: Learning Robust Visual Features without Supervision*
