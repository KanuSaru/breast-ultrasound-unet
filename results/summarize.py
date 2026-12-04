"""Prints the README's results tables from the results.json files in this folder.

    python results/summarize.py

Each U-Net notebook was trained three times on the same split (training seeds 42, 1 and 2);
nnU-Net once. Test-set means are averaged over runs, with the standard deviation across runs.
"""
import json
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
NAMES = {"clean_protocol": "Clean protocol", "improved": "Improved", "nnunet_baseline": "nnU-Net"}


def runs(notebook: str) -> list[dict]:
    files = sorted((HERE / notebook).glob("training_seed_*/results.json")) or sorted((HERE / notebook).glob("*results.json"))
    return [json.loads(f.read_text()) for f in files]


def across(values: list[float], percent=False) -> str:
    fmt = (lambda v: f"{v:.1%}") if percent else (lambda v: f"{v:.2f}")
    if len(values) == 1:
        return fmt(values[0])
    spread = f"{stdev(values) * 100:.1f} pp" if percent else f"{stdev(values):.2f}"
    return f"{fmt(mean(values))} ± {spread}"


def counts(values: list[int]) -> str:
    # Images per run: the value itself for one run, else the range across runs.
    return str(values[0]) if len(values) == 1 else f"{min(values)}–{max(values)}"


def overall_table() -> str:
    rows = ["| Test set, 96 images | runs | Dice, mean | Dice, median | IoU, mean | Pixel accuracy | Dice 0 | Dice below 0.1 | Dice 0.8 or more |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for notebook, name in NAMES.items():
        results = runs(notebook)
        if not results:
            continue
        dice = [[r["dice"] for r in res["test"]["per_image"]] for res in results]
        rows.append("| " + " | ".join([
            name, str(len(results)),
            across([res["test"]["all"]["dice"]["mean"] for res in results]),
            across([median(d) for d in dice]),
            across([res["test"]["all"]["iou"]["mean"] for res in results]),
            across([res["test"]["all"]["pixel_accuracy"]["mean"] for res in results], percent=True),
            *(counts([sum(test(x) for x in d) for d in dice])
              for test in (lambda x: x == 0, lambda x: x < 0.1, lambda x: x >= 0.8)),
        ]) + " |")
    return "\n".join(rows)


def class_table() -> str:
    rows = ["| Test-set Dice, mean | Benign (65) | Malignant (31) |", "| --- | --- | --- |"]
    for notebook, name in NAMES.items():
        results = runs(notebook)
        if results:
            rows.append(f"| {name} | " + " | ".join(across([res["test"][c]["dice"]["mean"] for res in results])
                                                     for c in ("benign", "malignant")) + " |")
    return "\n".join(rows)


def per_run() -> str:
    lines = []
    for notebook, name in NAMES.items():
        for res in runs(notebook):
            seed = res.get("training_seed", res.get("seed"))
            stop = f", epoch {res['best_epoch']} of {res['epochs_run']}" if "best_epoch" in res else ""
            lines.append(f"- {name}, training seed {seed}{stop}: test Dice {res['test']['all']['dice']['mean']:.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(overall_table(), class_table(), per_run(), sep="\n\n")
