#!/usr/bin/env sh
# Full pipeline, from downloaded raw data to an exported, tested model.
# Needs data/raw/plantvillage.zip, data/raw/splits/, data/raw/leaf_grouping/ (see README).
# Usage: sh scripts/pipeline.sh <backbone>      e.g. efficientnet_b0.ra_in1k
set -eu
BB="${1:?backbone name, see reports/pilot.csv}"
PY="${PYTHON:-python}"
$PY -m cdd.prepare                       # leakage-safe manifest
$PY -m cdd.plantdoc                      # field photos (never trained on)
[ -f reports/pilot.csv ] || $PY -m cdd.features pilot
$PY -m cdd.features extract "$BB" --views center,aug0
$PY -m cdd.train "$BB" --views center,aug0
$PY -m cdd.export
$PY -m pytest -q
