# Model card: crop-disease-detector (DINOv2-small + linear head)

**Model:** frozen `vit_small_patch14_dinov2.lvd142m` embeddings (384-d) -> linear head (weight decay 1e-4) ->
temperature scaling -> softmax, exported as one ONNX graph. 38 PlantVillage classes (14 crops).
**Weights:** `model.onnx` (82.7 MB) on the Hugging Face Hub: `TheRealDude002/crop-disease-detector-dinov2s`.
`artifacts/meta.json` (classes, temperature, abstain thresholds) and `head.pt` are in this repo.

## Training and selection
- Trained on PlantVillage train only, with a centre-crop view plus one field-like augmented view per image.
- Leaf-grouped split: 0 leaves shared between train and test (checked on every run; 56 test images dropped).
- Head chosen on PlantDoc *train* (field-like selection set), not on the locked test sets.
  Candidates: `reports/cv.csv`.

## Results (locked test sets, scored once; 95% CIs by leaf-level cluster bootstrap)
| Set | Metric | Value | 95% CI |
|---|---|---|---|
| PlantVillage test (lab, n=10,653, 4,227 leaves) | accuracy | 0.987 | 0.984-0.990 |
| | macro-F1 | 0.983 | 0.978-0.987 |
| | ECE with a lab-fitted temperature (deployed temperature: 0.326) | 0.016 | |
| PlantDoc test (field, n=236, 27 classes) | accuracy (38-way) | 0.373 | 0.314-0.432 |
| | top-3 accuracy | 0.678 | 0.619-0.737 |
| | accuracy with crop known | 0.555 | 0.496-0.619 |
| | chance with crop known | 0.360 | |
| | macro-F1 | 0.362 | |
| | ECE | 0.084 | |

Selective prediction on PlantDoc test: with all 38 classes the chosen threshold accepts 0.4% of photos
and none are correct (it does not work). With the crop selected it accepts 29.2% of photos at 82.6% accuracy.

## Known limitations
- **Large lab-to-field gap:** 98.7% lab vs 37.3% field. Do not read the lab number as field performance.
- The PlantDoc test set is small (236 images), so field intervals are wide.
- Common field confusions (`reports/confusions_plantdoc.csv`): corn common rust -> northern leaf blight,
  tomato early blight -> late blight, potato early blight -> tomato late blight, strawberry healthy -> raspberry healthy.
- Tomato bacterial spot and leaf mold score 0 recall on the field set.
- Only 38 classes; unseen crops or diseases are forced into the nearest class.
- **Temperature:** the deployed temperature is fitted on field-like data (PlantDoc train), so field
  probabilities are reasonably calibrated (field ECE 0.084). On clean lab photos it makes the model
  under-confident: lab ECE is 0.326 with the deployed temperature, against 0.016 with a lab-fitted one.
- The abstain rule is only useful when the user selects the crop. The app should require or strongly prompt for it.
- Grouped CV: trained on a Colab copy of PlantVillage whose coarse `cv_group`s differ from the original
  local copy (1,392 vs 1,216; same leaf groups and split sizes). On the Colab copy `Raspberry___healthy`
  (2 CV groups) has no training images in one CV fold, so that fold's CV figures are slightly pessimistic
  and `tests/test_splits.py::test_grouped_cv_folds_do_not_share_groups` fails there; it passes on the local
  copy. Cause not yet traced. The locked test sets and the leakage check are unaffected.
