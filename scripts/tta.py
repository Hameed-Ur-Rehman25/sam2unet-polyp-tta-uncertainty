"""Inference-only improvement: flip test-time augmentation (TTA) + uncertainty maps.

Run from the SAM2-UNet folder. No retraining, nothing tuned on test data: the four
views are the flips the model was already trained with. Baseline = the un-flipped
view from the same pass, so both columns share one model and one preprocessing.
"""
import functools, glob, json, os, subprocess, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, ".")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    import sam2.build_sam as b
    b.build_sam2 = functools.partial(b.build_sam2, device="cpu")

from SAM2UNet import SAM2UNet  # noqa: E402
from dataset import TestDataset  # noqa: E402

CKPT = "/content/latest.pth"
DATA = "/content/data/TestDataset"
BASE = "/content/drive/MyDrive/DL_Project_results/baseline"
OUT = "/content/drive/MyDrive/DL_Project_results/tta"
TESTS = ["CVC-300", "CVC-ClinicDB", "Kvasir", "ETIS-LaribPolypDB", "CVC-ColonDB"]  # smallest first: less lost on disconnect
VIEWS = [(), (3,), (2,), (2, 3)]  # none, horizontal, vertical, both


def to_u8(prob):
    """Same post-processing as the authors' test.py."""
    prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
    return (prob * 255).astype(np.uint8)


def dice(pred, gt):
    return float((2 * (pred & gt).sum() + 1e-8) / (pred.sum() + gt.sum() + 1e-8))


def main():
    os.makedirs(OUT, exist_ok=True)
    model = SAM2UNet().to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=True)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: total {total/1e6:.1f} M, trainable {train/1e6:.1f} M", flush=True)

    for name in TESTS:
        done = f"{OUT}/{name}.json"
        if os.path.exists(done):
            print(open(done).read(), flush=True)
            continue
        root = f"{DATA}/{name}"
        loader = TestDataset(f"{root}/images/", f"{root}/masks/", 352)
        pred_dir = f"/content/preds_tta/{name}"
        os.makedirs(pred_dir, exist_ok=True)
        os.makedirs(f"{OUT}/maps/{name}", exist_ok=True)
        rows, t_one, t_four = [], 0.0, 0.0
        wrong_unsure = n_unsure = wrong_sure = n_sure = 0
        for _ in range(loader.size):
            image, gt, fname = loader.load_data()
            image = image.to(DEVICE)
            probs = []
            t0 = time.time()
            with torch.no_grad():
                for dims in VIEWS:
                    x = torch.flip(image, dims) if dims else image
                    logit = model(x)[0]
                    if dims:
                        logit = torch.flip(logit, dims)
                    logit = F.interpolate(logit, size=gt.shape, mode="bilinear", align_corners=False)
                    probs.append(logit.sigmoid()[0, 0].cpu().numpy())
                    if not dims:
                        t_one += time.time() - t0
            t_four += time.time() - t0
            stack = np.stack(probs)
            base, tta, std = to_u8(stack[0]), to_u8(stack.mean(0)), stack.std(0)
            stem = os.path.splitext(fname)[0]
            Image.fromarray(tta).save(f"{pred_dir}/{stem}.png")

            if not rows:  # self-check: our un-flipped view must match test.py's saved mask
                ref = f"/content/preds/{name}/{stem}.png"
                if os.path.exists(ref):
                    diff = np.abs(np.array(Image.open(ref), dtype=int) - base.astype(int)).mean()
                    assert diff < 2, f"baseline view differs from test.py output (mean diff {diff:.2f})"
                    print(f"{name}: self-check passed (mean diff {diff:.3f})", flush=True)

            g, pb, pt, unsure = gt > 127, base > 127, tta > 127, std > 0.1
            wrong = pt != g
            wrong_unsure += int((wrong & unsure).sum()); n_unsure += int(unsure.sum())
            wrong_sure += int((wrong & ~unsure).sum()); n_sure += int((~unsure).sum())
            rows.append(dict(image=stem, area=float(g.mean()), dice_base=dice(pb, g),
                             dice_tta=dice(pt, g), uncertainty=float(std.sum() / max(pt.sum(), 1))))
            Image.fromarray((np.clip(std / 0.5, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/maps/{name}/{stem}.png")

        r = subprocess.run([sys.executable, "eval.py", "--dataset_name", name, "--pred_path", pred_dir,
                            "--gt_path", f"{root}/masks/"], check=True, capture_output=True, text=True)
        block = r.stdout[r.stdout.rfind(name + "\n"):]
        n = len(rows)
        result = dict(
            dataset=name, n=n,
            tta_metrics={l.split(":")[0]: float(l.split(":")[1]) for l in block.splitlines()[1:] if ":" in l},
            mean_dice05_base=float(np.mean([x["dice_base"] for x in rows])),
            mean_dice05_tta=float(np.mean([x["dice_tta"] for x in rows])),
            improved=sum(x["dice_tta"] > x["dice_base"] + 0.005 for x in rows),
            worsened=sum(x["dice_tta"] < x["dice_base"] - 0.005 for x in rows),
            sec_per_image_base=t_one / n, sec_per_image_tta=t_four / n,
            error_rate_unsure=wrong_unsure / max(n_unsure, 1), error_rate_sure=wrong_sure / max(n_sure, 1),
            device=DEVICE, params_total_M=total / 1e6, params_trainable_M=train / 1e6,
        )
        json.dump(rows, open(f"{OUT}/{name}_per_image.json", "w"))
        subprocess.run(["bash", "-c", f"cd {pred_dir} && zip -qr {OUT}/predictions_{name}.zip ."], check=True)
        json.dump(result, open(done, "w"))
        print("RESULT " + json.dumps(result), flush=True)
    print("TTA ALL DONE", flush=True)


if __name__ == "__main__":
    main()
