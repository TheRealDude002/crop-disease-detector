# Plan

## Goal
A crop-disease detector a farmer can use from a phone: upload or photograph a leaf, get a
diagnosis, a calibrated confidence, and treatment guidance. It must be deployable for free and
run on CPU.

## Honest-evaluation design (the "backtest")
PlantVillage is famous for inflated scores: many photos of the same physical leaf, one uniform
lab background. A random split leaks leaves between train and test. So:

| Layer | Purpose |
|-------|---------|
| Leaf-grouped split (official `leaf-map.json`) | No leaf appears in both train and test. |
| Grouped stratified K-fold on train | Model selection and hyper-parameters, never touching test. |
| Locked PlantVillage test set | Evaluated once, at the end. |
| PlantDoc field-photo test set | Measures lab-to-field shift, the number that matters for real use. |
| Bootstrap 95% CIs | Every headline metric has an interval. |
| Calibration (ECE) + temperature scaling | Confidence must mean something. |
| Selective prediction (accuracy vs coverage) | The app abstains ("retake photo / ask an expert") when unsure. |
| Per-class report + confusion pairs | Find which diseases get confused. |

## Compute constraint
Development machine: 2-core i5-5300U, 8 GB RAM, no GPU. So the approach is frozen pretrained
embeddings + a trained head, not full fine-tuning.
1. Pilot several pretrained backbones on a grouped subset, scoring each on lab and field data
   and on speed.
2. Run the best affordable backbone over the full data once, with a few augmented views.
3. Train and tune heads on cached embeddings (seconds per fit, so CV is cheap).
4. Export backbone + head as a single ONNX graph for fast CPU inference.

## Deliverables
- `src/cdd/` package: data prep, features, training, evaluation, inference
- `reports/` metrics, plots, model card
- `app/` FastAPI service + mobile-friendly web UI, Dockerfile (Hugging Face Space / Render ready)
- Tests for the data splits (leakage check) and the API
