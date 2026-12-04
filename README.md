# breast-ultrasound-unet

[![tests](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml/badge.svg)](https://github.com/KanuSaru/breast-ultrasound-unet/actions/workflows/tests.yml)

English · [Español](README.es.md)

A U-Net that outlines breast tumors in ultrasound images, trained on the public BUSI dataset. It's the model behind:

- E. F. Donado-Fonseca, book chapter (2024): [doi:10.17081/r.book.2025.01.16118](https://doi.org/10.17081/r.book.2025.01.16118)
- E. F. Donado-Fonseca, journal article (2026): [doi:10.22490/25394088.10453](https://doi.org/10.22490/25394088.10453)

This repository keeps the published notebook as it was, adds a re-run of the same model under a stricter evaluation, so both sets of numbers can be read side by side, and then tries to do better on that same protocol.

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

Run on a Kaggle T4 GPU (Keras 3.13). Test set: 96 images (65 benign, 31 malignant), never seen during training or model selection. Training a network this small varies from run to run, so the notebook was trained three times on the same split (training seeds 42, 1 and 2), and the numbers are the mean ± standard deviation across those runs.

| | Published notebook | Clean protocol (test set, 3 runs) |
| --- | --- | --- |
| Pixel accuracy | 94.9 % (on the images used for early stopping) | 93.8 % ± 0.3 |
| Dice, mean (median) | not measured | 0.65 ± 0.03 (0.76) |
| IoU, mean | not measured | 0.55 ± 0.04 |
| Benign / malignant Dice, mean | not measured | 0.68 / 0.61 |

What the numbers say:

- **Pixel accuracy barely moves; Dice tells a different story.** Under the stricter protocol pixel accuracy is 93.8 %, close to the published 94.9 %. But the mean Dice is 0.65, because the model misses some tumors entirely or almost entirely: in each run 4 to 7 of the 96 test images score 0 and 7 to 12 score below 0.1, while only 40 to 50 score 0.8 or more. A blank prediction still gets most pixels right, which is why pixel accuracy hides those misses.
- **A single run isn't enough.** The three runs scored 0.69, 0.62 and 0.65, and an earlier run of the same code with seed 42 (before this notebook) scored 0.59, so GPU training isn't exactly repeatable even with a fixed seed; early stopping lands on a different epoch each time (39 to 62).
- **Malignant cases score lower** (mean Dice 0.61 against 0.68 for benign).
- **The two pixel accuracies aren't strictly comparable.** They come from different splits, and the published one was measured on the images that also chose the stopping epoch.

![Worst, median and best test cases by Dice](results/clean_protocol/test_examples.png)

The worst, median and best test images by Dice in the seed-42 run, chosen automatically. Its training curves are in [`results/clean_protocol/training_curves.png`](results/clean_protocol/training_curves.png), and every run's per-image scores, with the exact split, are in [`results/clean_protocol/`](results/clean_protocol/).

## Improving it

The re-run's main weakness is missed tumors, not rough outlines. Two more notebooks attack that on **the same split and test set**, so all the numbers are comparable:

| | [`notebooks/improved.ipynb`](notebooks/improved.ipynb) | [`notebooks/nnunet_baseline.ipynb`](notebooks/nnunet_baseline.ipynb) |
| --- | --- | --- |
| Model | U-Net decoder on an EfficientNet-B0 encoder pretrained on ImageNet | [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)'s self-configured 2D U-Net (PyTorch) |
| Loss | cross-entropy + Dice | nnU-Net's default (cross-entropy + Dice) |
| Augmentation | horizontal flips, rotation, scaling, shifts, mild elastic warps, brightness/contrast, speckle noise | nnU-Net's default |
| Input | padded to a square (no stretching), 256×256 | nnU-Net's choice, at native resolution |
| Optimizer | AdamW, warm-up then cosine decay | nnU-Net's default (SGD, polynomial decay), 180 epochs instead of 1,000 to fit a Kaggle session (250 ran past its 12-hour limit) |
| Early stopping watches | validation Dice | nnU-Net's final checkpoint |
| Threshold and post-processing | chosen on the validation set: threshold, keep the largest region, fill holes; predictions averaged with the mirrored image | nnU-Net's default mirroring (along both axes, vertical included, also in training; the improved notebook never flips vertically) |

Both are scored at each image's original resolution against the union of its masks; the re-run above was scored at 256×256. Dice changes little with resolution, but it's worth knowing when comparing.

nnU-Net is there as a yardstick: it's the standard baseline in medical image segmentation and hard to beat. If the improved U-Net gets close to it, the remaining gap is mostly the data. SAM-based models such as MedSAM were left out because they need a box or point prompt for each image, and transformer hybrids (TransUNet, Swin-UNet) rarely beat a well-tuned CNN on a dataset this small.

### Results

The same test set: three training runs of each U-Net and one of nnU-Net, which takes about 10 hours (`python results/summarize.py` rebuilds these tables from the files in `results/`):

| Test set, 96 images | Dice, mean | Dice, median | IoU, mean | Pixel accuracy | Dice 0 | Dice below 0.1 | Dice 0.8 or more |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clean protocol | 0.65 ± 0.03 | 0.76 ± 0.05 | 0.55 ± 0.04 | 93.8 % ± 0.3 | 4–7 | 7–12 | 40–50 |
| Improved | **0.79 ± 0.00** | **0.91 ± 0.00** | **0.72 ± 0.00** | 95.6 % ± 0.2 | 3–5 | 5–7 | 72–73 |
| nnU-Net (1 run) | 0.77 | 0.90 | 0.69 | 94.6 % | 3 | 7 | 70 |

| Test-set Dice, mean | Benign (65) | Malignant (31) |
| --- | --- | --- |
| Clean protocol | 0.68 ± 0.04 | 0.61 ± 0.02 |
| Improved | 0.83 ± 0.00 | 0.71 ± 0.00 |
| nnU-Net (1 run) | 0.80 | 0.71 |

What the numbers say:

- **The improved model is clearly better and far more stable.** Mean Dice goes from 0.65 to 0.79, the median from 0.76 to 0.91, and about three quarters of the test images now score 0.8 or more. Its three runs scored 0.790, 0.793 and 0.793, against a spread of 0.62 to 0.69 for the clean protocol.
- **The improved U-Net holds its own against nnU-Net.** nnU-Net's test Dice is 0.77 (median 0.90), against 0.79 for the improved model, with the same score on malignant tumors (0.71) and a slightly lower one on benign ones (0.80 against 0.83). nnU-Net ran once, for 180 epochs instead of its usual 1,000, so it is probably a little short of its best; still, the improved model is about as good as the standard baseline, and the remaining errors look more like the data than the method.
- **Most of the gain comes from the model and training, not post-processing.** Choosing the threshold, keeping the largest region and filling holes raised validation Dice only from 0.794 to 0.796 in the seed-42 run.
- **Some tumors are still missed.** 3 to 5 test images per run still score 0, and one of them, benign (422), scores 0 in every run of every model, nnU-Net included.
- **Malignant tumors stay harder** (0.71 against 0.83 for benign).
- The improved model is scored at each image's original resolution and the clean protocol at 256×256; Dice changes little with resolution, so this doesn't explain the gap.

![Worst, median and best test cases by Dice, improved model](results/improved/test_examples.png)

Training curves are in [`results/improved/training_curves.png`](results/improved/training_curves.png), and every run's per-image scores and chosen settings are in [`results/improved/`](results/improved/).

![Worst, median and best test cases by Dice, nnU-Net](results/nnunet_baseline/test_examples.png)

nnU-Net's per-image scores are in [`results/nnunet_baseline/`](results/nnunet_baseline/).

## Data

[BUSI](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset): 780 breast ultrasound images from Baheya Hospital (Cairo) with tumor masks drawn by radiologists. Like the original, this uses the benign (437) and malignant (210) images; the normal ones have no tumor to outline. The images aren't included here; download them from Kaggle.

> Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28 (2020) 104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)

## Run it

On Kaggle, with a free GPU, using the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli):

```bash
kaggle kernels push -p kaggle/clean_protocol --accelerator NvidiaTeslaT4   # uploads the notebook and runs it
kaggle kernels status erickdonado/busi-u-net-clean-protocol
kaggle kernels output erickdonado/busi-u-net-clean-protocol -p outputs/
```

Each notebook has its own folder in `kaggle/` with its `kernel-metadata.json`: `clean_protocol` (`busi-u-net-clean-protocol`), `improved` (`busi-u-net-improved`) and `nnunet_baseline` (`busi-nnu-net-baseline`). The last two need internet on, which their metadata asks for, to download the ImageNet weights and to install nnU-Net. To run them under your own account, change `id` in the metadata to `your-username/...` and use that in the last two commands.

In both U-Net notebooks `SEED` fixes the split and `TRAINING_SEED` (42 unless changed) sets the starting weights, shuffling and augmentation; the three runs above changed only `TRAINING_SEED`. On a GPU the same seed doesn't give exactly the same result twice, so it picks a run rather than reproducing one. The published notebook also runs on Kaggle, unchanged except for finding the dataset folder: [Breast Cancer Segmentation USB original](https://www.kaggle.com/code/erickdonado/breast-cancer-segmentation-usb-original). The improved notebook is public on Kaggle too, with its outputs: [BUSI U-Net: improved](https://www.kaggle.com/code/erickdonado/busi-u-net-improved).

Or locally, with the dataset unpacked and any Keras 3 backend (PyTorch for nnU-Net): set `DATA` in the notebook's *Settings* cell, then run every cell.

```bash
pip install -r requirements.txt
jupyter lab notebooks/clean_protocol.ipynb
```

Each notebook walks through its method step by step, like the original. The clean-protocol one writes `results.json` (every metric, per image and per class, and which images went into each split), `history.json`, `training_curves.png`, `test_examples.png` (the best, median and worst test cases by Dice, so the examples aren't hand-picked) and the trained model; the improved one writes the same files with an `improved_` prefix, and the nnU-Net one writes `nnunet_results.json` and `nnunet_test_examples.png` (its checkpoints stay in its temporary work folder). On a CPU it's very slow: the first epoch took about 11 minutes on a Steam Deck's CPU, against about 5 seconds per epoch on the T4.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They run the notebooks' own code (their cells tagged `library`) and check the parts that don't need a GPU on a small fake dataset: that every image is found with all of its masks, that the split is stratified, complete, has no overlap, doesn't depend on file order and is the same in all three notebooks, that masks are merged, that Dice and IoU give the right values, that padding is undone back to the original size, that test-time flipping is undone along the right axis, that augmentation keeps each image aligned with its mask, that post-processing and the threshold choice work, and that the nnU-Net export has the right files and labels.

## License

MIT for the code. BUSI has its own terms; see the dataset page.
