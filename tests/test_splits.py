"""Leakage and data-contract checks. Data-dependent tests skip when data/ has not been built."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cdd.common import DATA, PLANTDOC_TO_PV
from cdd.prepare import _base, _components, _key, _prefix_num

ROOT = Path(__file__).resolve().parents[1]
CLASSES = sorted(k for k in json.loads((ROOT / "app" / "treatments.json").read_text(encoding="utf-8")) if not k.startswith("_"))
MAN = DATA / "manifest.csv"
needs_data = pytest.mark.skipif(not MAN.exists(), reason="run `python -m cdd.prepare` first")


def test_key_normalisation():
    assert _key("raw/color/X___y/uuid___Mary_HL 9155.JPG") == "mary_hl 9155"
    assert _base("jr_hl 9890 copy") == "jr_hl 9890"
    assert _base("rs_lb 4479 (1)") == "rs_lb 4479"
    assert _prefix_num("frec_scab 3335") == ("frec_scab", 3335)


def test_union_find_merges_transitively():
    comp, _ = _components(3, [["a"], ["a", "b"], ["b"]])
    assert comp[0] == comp[1] == comp[2]


def test_guidance_and_mapping_cover_all_classes():
    assert len(CLASSES) == 38
    assert set(PLANTDOC_TO_PV.values()) <= set(CLASSES)


@needs_data
def test_no_leaf_in_both_train_and_test():
    m = pd.read_csv(MAN)
    tr = set(m[m.split == "train"].leaf_group)
    te = set(m[m.split == "test"].leaf_group)
    assert not tr & te


@needs_data
def test_copies_share_a_group():
    m = pd.read_csv(MAN)
    m["base"] = m.label + "|" + [_base(_key(r)) for r in m.rel]
    assert (m.groupby("base").leaf_group.nunique() == 1).all()


@needs_data
def test_cv_groups_are_coarser_than_leaf_groups():
    m = pd.read_csv(MAN)
    assert (m.groupby("leaf_group").cv_group.nunique() == 1).all()


@needs_data
def test_every_class_on_both_sides():
    m = pd.read_csv(MAN)
    assert sorted(m[m.split == "train"].label.unique()) == CLASSES
    assert sorted(m[m.split == "test"].label.unique()) == CLASSES


@needs_data
def test_grouped_cv_folds_do_not_share_groups():
    from sklearn.model_selection import StratifiedGroupKFold
    m = pd.read_csv(MAN)
    tr = m[m.split == "train"].reset_index(drop=True)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tr)), tr.label, tr.cv_group):
        assert not set(tr.cv_group[a]) & set(tr.cv_group[b])
        assert tr.label[a].nunique() == 38  # every class still trainable in every fold


@pytest.mark.skipif(not (DATA / "plantdoc_manifest.csv").exists(), reason="run `python -m cdd.plantdoc` first")
def test_plantdoc_is_separate_and_mapped():
    p = pd.read_csv(DATA / "plantdoc_manifest.csv")
    assert set(p.split) == {"pd_train", "pd_test"}
    assert set(p.label.dropna()) <= set(CLASSES)
