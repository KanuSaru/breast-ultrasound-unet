# breast-ultrasound-unet

[![tests](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml/badge.svg)](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml)

English · [Español](README.es.md)

A U-Net that outlines breast tumors in ultrasound images, trained on the public BUSI dataset. It's the model behind:

- E. F. Donado-Fonseca, book chapter (2024): [doi:10.17081/r.book.2025.01.16118](https://doi.org/10.17081/r.book.2025.01.16118)
- E. F. Donado-Fonseca, journal article (2026): [doi:10.22490/25394088.10453](https://doi.org/10.22490/25394088.10453)

This repository keeps the published notebook as it was and adds a re-run of the same model under a stricter evaluation, so both sets of numbers can be read side by side.

## Two versions

| | Published notebook ([`notebooks/original.ipynb`](notebooks/original.ipynb)) | Re-run ([`notebooks/clean_protocol.ipynb`](notebooks/clean_protocol.ipynb)) |
| --- | --- | --- |
| Model | U-Net, 16 base filters, average pooling, dropout 0.1, 256×256 input | same |
| Training | Adam, binary cross-entropy, up to 75 epochs, early stopping after 15 without improvement | same |
| Split | 80 / 20, in the order Python's `set()` returns the files, which changes between runs | 70 / 15 / 15 train / validation / test, by class, with a fixed seed |
| Early stopping watches | the test set | the validation set; the test set is used once, at the end |
| Images with two tumor masks | only the first mask | the union of all masks |
| Reported | pixel accuracy | Dice and IoU per image, with pixel accuracy for comparison |

Why those changes matter:

- **Stopping on the test set** picks the epoch that happens to do best on those same images, so the test score comes out optimistic.
- **Pixel accuracy** is dominated by background: most of each image isn't tumor, so a model that draws the outline poorly can still score above 90 %. Dice and IoU measure how much the predicted and true tumor areas overlap.
- **A split that changes between runs** means a result can't be reproduced exactly.

## Results

Re-run on a Kaggle T4 GPU (Keras 3.13, seed 42). Early stopping chose epoch 38 of 53. Test set: 96 images (65 benign, 31 malignant), never seen during training or model selection.

| | Published notebook | Re-run (test set) |
| --- | --- | --- |
| Pixel accuracy | 94.9 % (on the images used for early stopping) | 93.5 % |
| Dice, mean ± SD (median) | not measured | 0.59 ± 0.35 (0.72) |
| IoU, mean ± SD (median) | not measured | 0.50 ± 0.33 (0.56) |

By class, on the test set:

| | n | Dice, mean (median) | IoU, mean (median) | Pixel accuracy |
| --- | --- | --- | --- | --- |
| Benign | 65 | 0.61 (0.78) | 0.53 (0.64) | 95.8 % |
| Malignant | 31 | 0.54 (0.70) | 0.44 (0.54) | 88.6 % |

What the numbers say:

- **Pixel accuracy barely moves; Dice tells a different story.** Under the stricter protocol pixel accuracy is 93.5 %, close to the published 94.9 %. But the mean Dice is 0.59, because the model misses some tumors entirely or almost entirely: 11 of the 96 test images score 0 and 20 score below 0.1, while 39 score 0.8 or more. A blank prediction still gets most pixels right, which is why pixel accuracy hides those misses.
- **Malignant cases score lower** (mean Dice 0.54 against 0.61 for benign), though the gap is small next to the spread within each class.
- **The two pixel accuracies aren't strictly comparable.** They come from different splits, and the published one was measured on the images that also chose the stopping epoch.

![Worst, median and best test cases by Dice](results/test_examples.png)

The worst, median and best test images by Dice, chosen automatically. Training curves are in [`results/training_curves.png`](results/training_curves.png), and every per-image score, with the exact split, is in [`results/results.json`](results/results.json).

## Data

[BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset): 780 breast ultrasound images from Baheya Hospital (Cairo) with tumor masks drawn by radiologists. Like the original, this uses the benign (437) and malignant (210) images; the normal ones have no tumor to outline. The images aren't included here; download them from Kaggle.

> Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)

## Run it

On Kaggle, with a free GPU, using the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli):

```bash
kaggle kernels push --accelerator NvidiaTeslaT4   # uploads the notebook with kernel-metadata.json and runs it
kaggle kernels status erickdonado/busi-u-net-clean-protocol
kaggle kernels output erickdonado/busi-u-net-clean-protocol -p outputs/
```

To run it under your own account, change `id` in `kernel-metadata.json` to `your-username/busi-u-net-clean-protocol` and use that in the last two commands.

Or locally, with the dataset unpacked and any Keras 3 backend: set `DATA` in the notebook's *Settings* cell, then run every cell.

```bash
pip install -r requirements.txt
jupyter lab notebooks/clean_protocol.ipynb
```

The notebook walks through the protocol step by step, like the original. It writes `results.json` (every metric, per image and per class, and which images went into each split), `history.json`, `training_curves.png`, `test_examples.png` (the best, median and worst test cases by Dice, so the examples aren't hand-picked) and the trained model. On a CPU it's very slow: the first epoch took about 11 minutes on a Steam Deck's CPU, against about 5 seconds per epoch on the T4.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They run the notebook's own code (its cells tagged `library`) and check the parts that don't need a GPU on a small fake dataset: that every image is found with all of its masks, that the split is stratified, complete, has no overlap and doesn't depend on file order, that masks are merged, and that Dice and IoU give the right values.

## License

MIT for the code. BUSI has its own terms; see the dataset page.
