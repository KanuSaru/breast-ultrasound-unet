"""Train and evaluate the U-Net on BUSI with a clean protocol.

Same model as the published notebook (notebooks/original.ipynb): same architecture,
input size, loss, optimizer, epochs and early stopping. What changes is how it is
measured:

- The split is fixed and reproducible: cases are sorted by name and shuffled with a
  seed, separately for benign and malignant, into train (70 %), validation (15 %) and
  test (15 %). The original split depended on the order of a Python set, which
  changes between runs.
- Early stopping watches the validation set. The test set is used once, at the end.
  The original stopped on the test set, so its test scores were optimistic.
- Images with more than one tumor mask (`_mask_1`, ...) get the union of their masks.
  The original read only the first one.
- Results are reported as Dice and IoU per image, the usual segmentation metrics.
  Pixel accuracy is also reported, only to compare with the original, since most
  pixels are background and it stays high even when the tumor outline is poor.

Run on Kaggle (see kaggle/README) or locally with the dataset unpacked:

    python train.py --data path/to/Dataset_BUSI_with_GT --out outputs/
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("benign", "malignant")  # "normal" has no tumor to segment, as in the original
IMAGE_NAME = re.compile(r"^(?P<stem>.+ \(\d+\))\.png$")


# ---------------------------------------------------------------- data

def find_cases(root: str | Path) -> list[dict]:
    """Every image of the segmented classes with all of its masks, sorted by name."""
    root = Path(root)
    cases = []
    for cls in CLASSES:
        folder = root / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"missing class folder: {folder}")
        names = sorted(p.name for p in folder.iterdir())
        for name in names:
            m = IMAGE_NAME.match(name)
            if not m:
                continue  # a mask, or something else
            stem = m["stem"]
            masks = sorted(n for n in names if n == f"{stem}_mask.png" or n.startswith(f"{stem}_mask_"))
            if not masks:
                raise FileNotFoundError(f"no mask for {folder / name}")
            cases.append({"class": cls, "image": str(folder / name), "masks": [str(folder / n) for n in masks]})
    return cases


def split_cases(cases: list[dict], seed: int = 42, fractions=(0.7, 0.15, 0.15)) -> dict[str, list[dict]]:
    """Stratified by class, reproducible, and independent of the order cases come in."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must add up to 1")
    splits = {"train": [], "val": [], "test": []}
    for cls in CLASSES:
        group = sorted((c for c in cases if c["class"] == cls), key=lambda c: c["image"])
        random.Random(f"{seed}-{cls}").shuffle(group)
        n_train = round(len(group) * fractions[0])
        n_val = round(len(group) * fractions[1])
        splits["train"] += group[:n_train]
        splits["val"] += group[n_train:n_train + n_val]
        splits["test"] += group[n_train + n_val:]
    return splits


def load_image(path: str, size: int) -> np.ndarray:
    """RGB in [0, 1], size x size x 3."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def load_mask(paths: list[str], size: int) -> np.ndarray:
    """Union of every mask of an image, binary, size x size x 1."""
    union = None
    for p in paths:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError(f"cannot read {p}")
        union = m > 127 if union is None else union | (m > 127)
    resized = cv2.resize(union.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return resized[..., None].astype(np.float32)


def load_split(cases: list[dict], size: int) -> tuple[np.ndarray, np.ndarray]:
    images = np.stack([load_image(c["image"], size) for c in cases])
    masks = np.stack([load_mask(c["masks"], size) for c in cases])
    return images, masks


# ---------------------------------------------------------------- metrics

def dice(pred: np.ndarray, true: np.ndarray) -> float:
    """Overlap of two binary masks, 2|A∩B| / (|A|+|B|). Two empty masks agree perfectly."""
    p, t = pred.astype(bool), true.astype(bool)
    total = p.sum() + t.sum()
    return 1.0 if total == 0 else float(2 * (p & t).sum() / total)


def iou(pred: np.ndarray, true: np.ndarray) -> float:
    """|A∩B| / |A∪B|. Two empty masks agree perfectly."""
    p, t = pred.astype(bool), true.astype(bool)
    union = (p | t).sum()
    return 1.0 if union == 0 else float((p & t).sum() / union)


def summarize(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "n": int(len(v))}


def evaluate(probabilities: np.ndarray, masks: np.ndarray, cases: list[dict], threshold: float = 0.5) -> dict:
    preds = probabilities >= threshold
    per_image = [{"image": Path(c["image"]).name, "class": c["class"],
                  "dice": dice(p, m), "iou": iou(p, m), "pixel_accuracy": float((p == m.astype(bool)).mean())}
                 for p, m, c in zip(preds, masks, cases)]
    report = {"threshold": threshold, "per_image": per_image}
    for group in ("all", *CLASSES):
        rows = [r for r in per_image if group in ("all", r["class"])]
        report[group] = {k: summarize([r[k] for r in rows]) for k in ("dice", "iou", "pixel_accuracy")}
    return report


# ---------------------------------------------------------------- model (unchanged from the original)

def build_unet(size: int = 256, filters: int = 16, dropout: float = 0.1):
    from keras import Input, Model
    from keras.layers import (Activation, AveragePooling2D, BatchNormalization, Conv2D, Conv2DTranspose,
                              Dropout, concatenate)

    def block(x, n):
        for _ in range(2):
            x = Conv2D(n, (3, 3), kernel_initializer="he_normal", padding="same")(x)
            x = BatchNormalization()(x)
            x = Activation("relu")(x)
        return x

    inputs = Input((size, size, 3))
    skips, x = [], inputs
    for k in range(4):
        x = block(x, filters * 2 ** k)
        skips.append(x)
        x = Dropout(dropout)(AveragePooling2D((2, 2))(x))
    x = block(x, filters * 16)
    for k in reversed(range(4)):
        x = Conv2DTranspose(filters * 2 ** k, (3, 3), strides=(2, 2), padding="same")(x)
        x = Dropout(dropout)(concatenate([x, skips[k]]))
        x = block(x, filters * 2 ** k)
    outputs = Conv2D(1, (1, 1), activation="sigmoid")(x)
    return Model(inputs=[inputs], outputs=[outputs])


# ---------------------------------------------------------------- run

def find_dataset(start: str | Path = "/kaggle/input") -> Path:
    for p in Path(start).rglob("Dataset_BUSI_with_GT"):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Dataset_BUSI_with_GT not found under {start}; pass --data")


def save_figures(history: dict, images, masks, probabilities, report: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, metric in enumerate(("loss", "accuracy")):
        ax[i].plot(history[metric], label="train")
        ax[i].plot(history[f"val_{metric}"], label="validation")
        ax[i].set_title(metric)
        ax[i].set_xlabel("epoch")
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)
    plt.close(fig)

    # The best, the median and the worst test cases by Dice, so the figure isn't cherry-picked.
    order = np.argsort([r["dice"] for r in report["per_image"]])
    picks = {"worst": order[0], "median": order[len(order) // 2], "best": order[-1]}
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    for row, (label, i) in enumerate(picks.items()):
        r = report["per_image"][i]
        ax[row, 0].imshow(images[i])
        ax[row, 0].set_title(f"{label}: {r['image']}", fontsize=9)
        ax[row, 1].imshow(masks[i][..., 0], cmap="gray", vmin=0, vmax=1)
        ax[row, 1].set_title("ground truth", fontsize=9)
        ax[row, 2].imshow(probabilities[i][..., 0] >= report["threshold"], cmap="gray", vmin=0, vmax=1)
        ax[row, 2].set_title(f"prediction (Dice {r['dice']:.2f})", fontsize=9)
        for a in ax[row]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "test_examples.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, help="Dataset_BUSI_with_GT folder (found automatically on Kaggle).")
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working") if Path("/kaggle/working").exists()
                    else Path("outputs"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import keras
    from keras.callbacks import EarlyStopping

    keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    splits = split_cases(find_cases(args.data or find_dataset()), seed=args.seed)
    data = {name: load_split(cases, args.size) for name, cases in splits.items()}
    print({name: len(cases) for name, cases in splits.items()})

    model = build_unet(args.size)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    fit = model.fit(*data["train"], validation_data=data["val"], epochs=args.epochs, batch_size=args.batch_size,
                    callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=args.patience,
                                             restore_best_weights=True, verbose=1)], verbose=2)
    history = {k: [float(x) for x in v] for k, v in fit.history.items()}
    best_epoch = int(np.argmin(history["val_loss"])) + 1

    results = {"seed": args.seed, "size": args.size, "best_epoch": best_epoch, "epochs_run": len(history["loss"]),
               "split": {name: [Path(c["image"]).name for c in cases] for name, cases in splits.items()},
               "keras": keras.__version__}
    for name in ("val", "test"):
        images, masks = data[name]
        probabilities = model.predict(images, verbose=0)
        results[name] = evaluate(probabilities, masks, splits[name])
    save_figures(history, *data["test"], probabilities, results["test"], args.out)

    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "history.json").write_text(json.dumps(history, indent=2))
    model.save(args.out / "unet_busi.keras")
    t = results["test"]["all"]
    print(f"test Dice {t['dice']['mean']:.3f} ± {t['dice']['std']:.3f}, IoU {t['iou']['mean']:.3f} "
          f"± {t['iou']['std']:.3f}, pixel accuracy {t['pixel_accuracy']['mean']:.3f} (n={t['dice']['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
