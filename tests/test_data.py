"""The parts of the protocol that don't need a GPU: finding cases, splitting, masks and metrics.

They run the code straight from notebooks/clean_protocol.ipynb, so the notebook is what gets tested.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "clean_protocol.ipynb"


def load_library(path=NOTEBOOK) -> dict:
    """Runs the notebook's cells tagged "library" (imports, data and metrics; no Keras) and returns what they define."""
    namespace = {"__name__": "clean_protocol"}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "library" in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
    return namespace


lib = load_library()
dice, evaluate, find_cases, iou = lib["dice"], lib["evaluate"], lib["find_cases"], lib["iou"]
load_image, load_mask, split_cases = lib["load_image"], lib["load_mask"], lib["split_cases"]


def square(size, x0, y0, x1, y1):
    m = np.zeros((size, size), np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


@pytest.fixture
def busi(tmp_path):
    """A tiny folder shaped like Dataset_BUSI_with_GT: 20 benign, 10 malignant, 2 normal."""
    root = tmp_path / "Dataset_BUSI_with_GT"
    for cls, n in (("benign", 20), ("malignant", 10), ("normal", 2)):
        (root / cls).mkdir(parents=True)
        for i in range(1, n + 1):
            stem = f"{cls} ({i})"
            cv2.imwrite(str(root / cls / f"{stem}.png"), np.full((40, 60, 3), i, np.uint8))
            cv2.imwrite(str(root / cls / f"{stem}_mask.png"), square(40, 2, 2, 10, 10)[:, :40])
    # benign (3) has a second tumor in a second mask file
    cv2.imwrite(str(root / "benign" / "benign (3)_mask_1.png"), square(40, 20, 20, 30, 30))
    return root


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
