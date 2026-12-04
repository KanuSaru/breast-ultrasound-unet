"""Shared test helpers: running a notebook's library cells, and a tiny fake BUSI folder."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def load_library(name: str) -> dict:
    """Runs a notebook's cells tagged "library" (no Keras, PyTorch or matplotlib) and returns what they define."""
    path = NOTEBOOKS / name
    namespace = {"__name__": path.stem}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "library" in cell["metadata"].get("tags", []):
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
    return namespace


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
