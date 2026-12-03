"""The improved and nnU-Net notebooks: same split as the clean protocol, padding, augmentation,
post-processing, threshold choice and the nnU-Net dataset export. No GPU, Keras or PyTorch needed."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import load_library, square

clean = load_library("clean_protocol.ipynb")
improved = load_library("improved.ipynb")
nnunet = load_library("nnunet_baseline.ipynb")


@pytest.mark.parametrize("lib", [improved, nnunet], ids=["improved", "nnunet"])
def test_same_cases_and_split_as_the_clean_protocol(busi, lib):
    cases = clean["find_cases"](busi)
    assert lib["find_cases"](busi) == cases
    for seed in (42, 7):
        assert lib["split_cases"](cases, seed=seed) == clean["split_cases"](cases, seed=seed)


def test_letterbox_keeps_the_aspect_ratio_and_undoes_cleanly():
    mask = np.zeros((60, 120), np.uint8)
    mask[10:30, 20:50] = 1
    small, meta = improved["letterbox"](mask, 64, cv2.INTER_NEAREST)
    assert small.shape == (64, 64) and meta == (60, 120, 32, 64)
    assert not small[32:].any()  # the padding is at the bottom
    back = improved["unletterbox"](small.astype(np.float32), meta)
    assert back.shape == (60, 120)
    assert improved["dice"](back >= 0.5, mask) > 0.9


def test_augmentation_keeps_image_and_mask_aligned():
    image = np.full((64, 64, 3), 40, np.float32)
    mask = np.zeros((64, 64, 1), np.float32)
    image[20:40, 24:44] = 220  # the "tumor" is the bright square
    mask[20:40, 24:44] = 1
    rng = np.random.default_rng(0)
    for _ in range(50):
        out_image, out_mask = improved["augment"](image, mask, rng)
        assert out_image.shape == (64, 64, 3) and out_mask.shape == (64, 64, 1)
        assert out_image.dtype == np.float32 and 0 <= out_image.min() and out_image.max() <= 255
        assert set(np.unique(out_mask)) <= {0.0, 1.0}
        inside = out_mask[..., 0] > 0
        assert inside.any()
        assert out_image[inside].mean() > out_image[~inside].mean() + 50


def test_augmentation_is_reproducible_with_a_seed():
    image = np.random.default_rng(1).uniform(0, 255, (32, 32, 3)).astype(np.float32)
    mask = np.zeros((32, 32, 1), np.float32)
    mask[8:16, 8:16] = 1
    a = improved["augment"](image, mask, np.random.default_rng(5))
    b = improved["augment"](image, mask, np.random.default_rng(5))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_post_processing():
    m = np.zeros((20, 20), bool)
    m[2:12, 2:12] = True   # big region with a hole
    m[6, 6] = False
    m[15:17, 15:17] = True  # small region
    largest = improved["keep_largest"](m)
    assert largest[3, 3] and not largest[15, 15]
    assert improved["fill_holes"](m)[6, 6] and not improved["fill_holes"](m)[0, 0]
    assert improved["keep_largest"](np.zeros((5, 5), bool)).sum() == 0
    probability = m.astype(float) * 0.8
    assert improved["binarize"](probability, 0.5, largest=True, fill=True).sum() == 100


def test_choose_settings_picks_the_best_threshold_on_validation():
    truth = np.zeros((10, 10), bool)
    truth[:, :5] = True
    probability = np.where(truth, 0.65, 0.0)
    probability[:, 5:7] = 0.45  # anything at or below 0.45 also grabs these columns
    cases = [{"image": "benign (1).png", "class": "benign"}]
    settings, grid = improved["choose_settings"]([probability], [truth], cases)
    assert settings["threshold"] > 0.45 and settings["threshold"] <= 0.65
    assert len(grid) == 36
    report = improved["score"]([probability], [truth], cases, settings)
    assert report["all"]["dice"]["mean"] == pytest.approx(1.0)
    assert report["benign"]["dice"]["n"] == 1


def test_nnunet_export(busi, tmp_path):
    cases = nnunet["find_cases"](busi)
    splits = nnunet["split_cases"](cases, seed=42)
    raw = tmp_path / "Dataset501_BUSI"
    ids = nnunet["write_nnunet_dataset"](splits, raw)

    assert nnunet["case_id"]({"class": "benign", "image": "x/benign (3).png"}) == "benign_003"
    dataset = json.loads((raw / "dataset.json").read_text())
    assert dataset["numTraining"] == len(splits["train"]) + len(splits["val"]) == 26
    assert dataset["labels"] == {"background": 0, "tumor": 1} and dataset["file_ending"] == ".png"
    assert len(list((raw / "imagesTr").iterdir())) == len(list((raw / "labelsTr").iterdir())) == 26
    assert sorted(p.name for p in (raw / "imagesTs").iterdir()) == sorted(f"{i}_0000.png" for i in ids["test"])

    image = cv2.imread(str(raw / "imagesTr" / f"{ids['train'][0]}_0000.png"), cv2.IMREAD_UNCHANGED)
    assert image.ndim == 2  # one grayscale channel
    label = cv2.imread(str(raw / "labelsTr" / f"{ids['train'][0]}.png"), cv2.IMREAD_UNCHANGED)
    assert set(np.unique(label)) == {0, 1} and label[5, 5] == 1


def test_nnunet_labels_merge_every_mask(busi, tmp_path):
    cases = nnunet["find_cases"](busi)
    first_train = nnunet["split_cases"](cases, seed=42)["train"][0]
    second = Path(first_train["masks"][0]).with_name(Path(first_train["image"]).stem + "_mask_9.png")
    cv2.imwrite(str(second), square(40, 20, 20, 30, 30))  # a second tumor for a training image
    splits = nnunet["split_cases"](nnunet["find_cases"](busi), seed=42)
    ids = nnunet["write_nnunet_dataset"](splits, tmp_path / "raw")
    label = cv2.imread(str(tmp_path / "raw" / "labelsTr" / f"{nnunet['case_id'](first_train)}.png"), cv2.IMREAD_UNCHANGED)
    assert nnunet["case_id"](first_train) in ids["train"]
    assert label[5, 5] == 1 and label[25, 25] == 1  # both masks

    split = nnunet["nnunet_splits"](ids)
    assert split == [{"train": sorted(ids["train"]), "val": sorted(ids["val"])}]
    assert not set(split[0]["train"]) & set(split[0]["val"])


def test_nnunet_scoring_matches_the_other_notebooks():
    truth = np.zeros((10, 10), bool)
    truth[:, :4] = True
    prediction = np.zeros((10, 10), bool)
    prediction[:, 2:6] = True
    report = nnunet["score_masks"]([prediction], [truth], [{"image": "a (1).png", "class": "malignant"}])
    assert report["all"]["dice"]["mean"] == pytest.approx(clean["dice"](prediction, truth)) == pytest.approx(0.5)
    assert report["malignant"]["iou"]["mean"] == pytest.approx(20 / 60)


def test_prediction_flip_is_undone_along_the_width():
    class LeftHalf:
        # A stand-in model that marks the left half of whatever it is shown.
        def predict(self, x, batch_size=None, verbose=0):
            assert x.flags["C_CONTIGUOUS"]  # the PyTorch backend refuses negative strides
            out = np.zeros(x.shape[:3] + (1,), np.float32)
            out[:, :, : x.shape[2] // 2] = 1
            return out

    split = {"x": np.zeros((1, 8, 8, 3), np.float32), "meta": [(8, 8, 8, 8)]}
    probability = improved["predict_full"](LeftHalf(), split)[0]
    assert probability.shape == (8, 8)
    assert np.allclose(probability, 0.5)  # the mirrored pass, flipped back, marks the right half
