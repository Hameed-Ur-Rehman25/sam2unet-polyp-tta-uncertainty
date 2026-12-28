"""Baseline analysis: paper comparison, per-image Dice by polyp size, loss curve, worst cases."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

OUT = "/content/drive/MyDrive/DL_Project_results/baseline"
DATA = Path("/content/data/TestDataset")
PAPER = {"Kvasir": (.928, .879), "CVC-ClinicDB": (.907, .856), "CVC-ColonDB": (.808, .730),
         "CVC-300": (.894, .827), "ETIS-LaribPolypDB": (.796, .723)}

table, rows = [], []
for name, (pd_, pi) in PAPER.items():
    text = open(f"{OUT}/metrics_{name}.txt").read()
    get = lambda k: float(re.search(re.escape(k) + r":\s+([\d.]+)", text).group(1))
    table.append((name, pd_, get("mDice"), pi, get("mIoU"), get("S_{alpha}"), get("MAE")))
    for f in sorted((DATA / name / "masks").iterdir()):
        g = np.array(Image.open(f).convert("L")) > 127
        p = np.array(Image.open(f"/content/preds/{name}/{f.stem}.png")) > 127
        tp = (g & p).sum()
        rows.append((name, f.stem, g.mean(), (2 * tp + 1e-8) / (g.sum() + p.sum() + 1e-8),
                     (tp + 1e-8) / (p.sum() + 1e-8), (tp + 1e-8) / (g.sum() + 1e-8)))

table = pd.DataFrame(table, columns=["dataset", "paper_mDice", "our_mDice", "paper_mIoU", "our_mIoU", "S_alpha", "MAE"])
table.to_csv(f"{OUT}/comparison.csv", index=False)
per = pd.DataFrame(rows, columns=["dataset", "image", "area", "dice", "precision", "recall"])
per.to_csv(f"{OUT}/per_image.csv", index=False)
per["size"] = pd.cut(per.area, [0, .05, .15, 1], labels=["small", "medium", "large"], include_lowest=True)
by = per.groupby(["dataset", "size"], observed=False)["dice"].agg(["mean", "count"]).round(3)
by.to_csv(f"{OUT}/by_size.csv")
overall = per.groupby("size", observed=False)["dice"].agg(["mean", "count"]).round(3)
overall.to_csv(f"{OUT}/by_size_overall.csv")
summary = per.groupby("dataset").agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                     dice=("dice", "mean"), failures=("dice", lambda d: int((d < .5).sum())),
                                     n=("dice", "size")).round(3)
summary.to_csv(f"{OUT}/precision_recall.csv")

loss = [float(x) for x in re.findall(r"loss:([\d.]+)", open(f"{OUT}/train_log.txt").read())]
plt.figure(figsize=(7, 3.5))
plt.plot(np.arange(len(loss)) / 4, loss)
plt.xlabel("epoch"); plt.ylabel("training loss"); plt.tight_layout()
plt.savefig(f"{OUT}/loss.png", dpi=150)

worst = per.sort_values("dice").groupby("dataset").head(1)
fig, ax = plt.subplots(len(worst), 3, figsize=(7.5, 2.4 * len(worst)))
for r, (_, w) in enumerate(worst.iterrows()):
    img = next((DATA / w.dataset / "images").glob(w.image + ".*"))
    panels = [Image.open(img).convert("RGB"), Image.open(DATA / w.dataset / "masks" / f"{w.image}.png").convert("L"),
              Image.open(f"/content/preds/{w.dataset}/{w.image}.png")]
    for c, (panel, title) in enumerate(zip(panels, [w.dataset, "ground truth", f"ours, Dice {w.dice:.2f}"])):
        ax[r, c].imshow(panel, cmap=None if c == 0 else "gray"); ax[r, c].set_title(title, fontsize=9); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/worst_cases.png", dpi=130)

print("ANALYSIS RESULT")
print(table.to_string(index=False))
print(overall.to_string())
print(by.to_string())
print(summary.to_string())
print(f"final logged loss mean (last 20): {np.mean(loss[-20:]):.3f}")
print("ANALYSIS DONE", flush=True)
