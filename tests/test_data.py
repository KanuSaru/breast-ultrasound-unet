"""The parts of the protocol that don't need a GPU: finding cases, splitting, masks and metrics.

They run the code straight from notebooks/clean_protocol.ipynb, so the notebook is what gets tested.
"""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from conftest import NOTEBOOKS, load_library

NOTEBOOK = NOTEBOOKS / "clean_protocol.ipynb"
lib = load_library("clean_protocol.ipynb")
dice, evaluate, find_cases, iou = lib["dice"], lib["evaluate"], lib["find_cases"], lib["iou"]
load_image, load_mask, split_cases = lib["load_image"], lib["load_mask"], lib["split_cases"]


def test_finds_every_case_with_all_its_masks(busi):
    cases = find_cases(busi)
    assert len(cases) == 30  # normal is left out, as in the original
    by_name = {Path(c["image"]).name: c for c in cases}
    assert [Path(m).name for m in by_name["benign (3).png"]["masks"]] == ["benign (3)_mask.png", "benign (3)_mask_1.png"]
    assert all(not Path(c["image"]).name.count("_mask") for c in cases)


def test_a_missing_mask_is_an_error(busi):
    (busi / "malignant" / "malignant (4)_mask.png").unlink()
    with pytest.raises(FileNotFoundError):
        find_cases(busi)


def test_split_is_stratified_disjoint_and_complete(busi):
    cases = find_cases(busi)
    s = split_cases(cases, seed=42)
    names = {k: [c["image"] for c in v] for k, v in s.items()}
    assert sorted(sum(names.values(), [])) == sorted(c["image"] for c in cases)
    assert len(set(sum(names.values(), []))) == 30
    counts = {k: {cls: sum(c["class"] == cls for c in v) for cls in ("benign", "malignant")} for k, v in s.items()}
    assert counts == {"train": {"benign": 14, "malignant": 7}, "val": {"benign": 3, "malignant": 2},
                      "test": {"benign": 3, "malignant": 1}}


def test_split_ignores_input_order_and_depends_on_seed(busi):
    cases = find_cases(busi)
    shuffled = cases[:]
    random.Random(0).shuffle(shuffled)
    assert split_cases(cases, seed=42) == split_cases(shuffled, seed=42)
    assert split_cases(cases, seed=42)["test"] != split_cases(cases, seed=7)["test"]


def test_masks_are_merged_and_binary(busi):
    m = load_mask([str(busi / "benign" / "benign (3)_mask.png"), str(busi / "benign" / "benign (3)_mask_1.png")], 40)
    assert m.shape == (40, 40, 1) and set(np.unique(m)) == {0.0, 1.0}
    assert m[5, 5, 0] == 1 and m[25, 25, 0] == 1  # both tumors


def test_images_are_rgb_in_unit_range(busi):
    img = load_image(str(busi / "benign" / "benign (7).png"), 32)
    assert img.shape == (32, 32, 3) and img.dtype == np.float32
    assert img.max() == pytest.approx(7 / 255)


def test_dice_and_iou():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :4] = True   # 40 pixels
    b[:, 2:6] = True  # 40 pixels, 20 shared
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(a, b) == pytest.approx(20 / 60)
    assert dice(a, a) == iou(a, a) == 1.0
    assert dice(a, ~a) == iou(a, ~a) == 0.0
    empty = np.zeros((10, 10), bool)
    assert dice(empty, empty) == iou(empty, empty) == 1.0
    assert dice(a, empty) == 0.0


def test_evaluate_reports_per_class():
    masks = np.zeros((3, 8, 8, 1), np.float32)
    masks[:, :4] = 1
    probs = np.zeros_like(masks)
    probs[0, :4] = 0.9   # perfect
    probs[1, :2] = 0.9   # half
    cases = [{"image": "a (1).png", "class": "benign"}, {"image": "b (1).png", "class": "benign"},
             {"image": "c (1).png", "class": "malignant"}]  # c predicts nothing
    r = evaluate(probs, masks, cases)
    assert [x["dice"] for x in r["per_image"]] == pytest.approx([1.0, 2 / 3, 0.0])
    assert r["benign"]["dice"]["mean"] == pytest.approx(5 / 6)
    assert r["malignant"]["dice"]["n"] == 1
    assert r["all"]["pixel_accuracy"]["mean"] == pytest.approx((1 + 0.75 + 0.5) / 3)


def test_library_cells_do_not_need_keras():
    assert "keras" not in "".join(
        "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        if "library" in c["metadata"].get("tags", []))
