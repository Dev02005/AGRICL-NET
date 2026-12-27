"""Our models against base paper 1 (PDSNets) on its own photos and with its own method (notebook 12).

From the paper (Zhao et al., Agriculture 2025, 15, 583): 80 photos per disease, 640 x 640 px; for each disease
60% drawn at random for training and 40% for testing; classes background / healthy leaf / spots; AdamW, learning
rate 0.0003 falling as (1 - epoch / 200) ** 0.9, batch 8, 200 epochs, class weights 1 / 3 / 6, flips and turns up
to 25 degrees; F1 from the pixel counts, then the mean over the three diseases.

The paper does not say which photos were drawn, so every model is trained on the same three draws (seeds 0, 1, 2).
Settings were fixed before any test photo was scored: always the weights after the last epoch, never a "best"
epoch. dev=True scores 25% of the *training* photos instead, for trying things out without seeing the test photos.

Models:
  linknet      LinkNet-ResNet18 with the paper's recipe, random start (the paper names no pretrained weights)
  linknet_pre  the same, starting from ImageNet weights
  ours         SAM2-UNet from notebook 10 (never saw these three diseases) with LeafSpotNet's full-size head
"""

from __future__ import annotations

import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..data.lesion_dataset import MEAN, STD
from ..data.pdsnets import load_image, load_label, load_records
from .common import seed_all
from .train_lesion_v2 import V2Config, WeightAverage, load_model

CLASSES = ("background", "healthy", "spots")
PAPER = {  # Table 2, F1 in percent: background, healthy leaf, spots
    "U-Net (paper)": (98.24, 91.56, 89.14),
    "DeepLabV3+ (paper)": (98.66, 93.05, 87.15),
    "LinkNet (paper)": (98.80, 93.05, 86.19),
    "PDSNet x1.0 (paper)": (98.55, 93.30, 86.38),
    "PDSNet x0.75 (paper)": (98.46, 92.74, 85.37),
    "PDSNet x0.5 (paper)": (98.49, 92.52, 84.87),
}


@dataclass
class PdsConfig:
    data_root: str
    out_dir: str
    model: str  # linknet, linknet_pre or ours
    disease: str
    seed: int = 0
    img_size: int = 640
    epochs: int = 200
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    dev: bool = False
    limit: int = 0  # >0: at most this many photos per part, for a smoke test
    repo_dir: str = ""  # the rest is for "ours" only
    size: str = "l"
    checkpoint: str | None = None
    warm_start: str = ""
    ema: float = 0.99

    @property
    def name(self) -> str:
        return f"{self.model}_{self.disease.replace(' ', '_')}_{self.seed}" + (
            "_dev" if self.dev else ""
        )


OURS = {"epochs": 100, "batch_size": 4, "lr": 5e-4, "weight_decay": 5e-4}


# ------------------------------------------------------------------ data
def split_records(records: list, seed: int, dev: bool = False) -> tuple[list, list]:
    """60% / 40% of one disease. dev: the training part again split 75% / 25%, the test photos
    stay unused."""
    recs = sorted(records, key=lambda r: r.image.name)
    random.Random(seed).shuffle(recs)
    n = round(0.6 * len(recs))
    train, test = recs[:n], recs[n:]
    if dev:
        k = round(0.75 * len(train))
        train, test = train[:k], train[k:]
    return train, test


def load_photos(records: list, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Photos (N, 3, H, W) and labels (N, H, W), both uint8."""
    xs, ys = [], []
    for r in records:
        y = load_label(r)
        img = load_image(r, y.shape[::-1])
        if y.shape != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
            y = np.asarray(Image.fromarray(y).resize((size, size), Image.NEAREST))
        xs.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))
        ys.append(torch.from_numpy(np.array(y)))
    return torch.stack(xs), torch.stack(ys)


def augment(
    x: torch.Tensor, y: torch.Tensor, strong: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The paper's flips and turns up to 25 degrees (uncovered corners: black, background).
    strong: also zoom 0.8 to 1.5 and small changes in brightness and contrast."""
    n, dev = len(x), x.device
    a = (torch.rand(n, device=dev) * 50 - 25) * torch.pi / 180
    z = 1 / (0.8 + 0.7 * torch.rand(n, device=dev)) if strong else torch.ones(n, device=dev)
    fx, fy = (torch.randint(0, 2, (2, n), device=dev) * 2 - 1).float()
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = z * a.cos() * fx, -z * a.sin()
    theta[:, 1, 0], theta[:, 1, 1] = z * a.sin() * fx, z * a.cos()
    theta[:, 1, :2] *= fy[:, None]
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    if strong:
        b, c = 0.85 + 0.3 * torch.rand(2, n, 1, 1, 1, device=dev)
        x = ((x * b - 0.5) * c + 0.5).clamp(0, 1)
    return x, y


def normalize(x: torch.Tensor) -> torch.Tensor:
    m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - m) / s


# ------------------------------------------------------------------ loss and scores
def soft_dice_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """1 - Dice per class over the whole batch, averaged over the classes."""
    p = logits.softmax(1)
    t = F.one_hot(y, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    return (1 - (2 * (p * t).sum(dims) + 1) / (p.sum(dims) + t.sum(dims) + 1)).mean()


def confusion(pred: np.ndarray, true: np.ndarray, classes: int = 3) -> np.ndarray:
    """Pixel counts, rows = true class, columns = predicted class."""
    return np.bincount(
        classes * true.ravel().astype(int) + pred.ravel(), minlength=classes**2
    ).reshape(classes, classes)


def f1_iou(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp, total = np.diag(cm).astype(float), cm.sum(0) + cm.sum(1)
    return 2 * tp / np.maximum(total, 1), tp / np.maximum(total - tp, 1)


def summarize(cms: list[np.ndarray]) -> dict:
    """Scores of one test part. f1 / iou: all pixels of the part counted together (the paper's definition);
    spots_f1_per_photo: mean over the photos that have spots, as our own lesion Dice is averaged."""
    f1, iou = f1_iou(np.sum(cms, axis=0))
    per_photo = [f1_iou(c)[0][2] for c in cms if c[2].sum()]
    sev = lambda c, ax: 100 * c.sum(ax)[2] / max(c.sum(ax)[1] + c.sum(ax)[2], 1)
    true, pred = (np.array([sev(c, ax) for c in cms]) for ax in (1, 0))
    return {
        "photos": len(cms),
        "f1": dict(zip(CLASSES, f1.tolist())),
        "iou": dict(zip(CLASSES, iou.tolist())),
        "f1_mean": float(f1.mean()),
        "spots_f1_per_photo": float(np.mean(per_photo)),
        "severity_rmse": float(np.sqrt(((pred - true) ** 2).mean())),
        "severity_r2": float(
            1 - ((pred - true) ** 2).sum() / max(((true - true.mean()) ** 2).sum(), 1e-9)
        ),
    }


# ------------------------------------------------------------------ one training
def build(cfg: PdsConfig) -> torch.nn.Module:
    if cfg.model == "ours":
        from ..models.leaf_spot_net import LeafSpotNet

        base = V2Config(cfg.data_root, cfg.out_dir, cfg.repo_dir, cfg.size, cfg.checkpoint)
        return LeafSpotNet(load_model(base, cfg.warm_start or None))
    from ..models.linknet import LinkNet18

    return LinkNet18(pretrained={"linknet": False, "linknet_pre": True}[cfg.model], classes=3)


def _outputs(out) -> tuple:
    return out if isinstance(out, tuple) else (out,)


@torch.no_grad()
def predict(model, x: torch.Tensor, device: str, flips=((),)) -> np.ndarray:
    """Class per pixel, one photo at a time. flips: mirrored copies whose answers are averaged."""
    model.eval()
    out = []
    for img in x:
        img, p = normalize(img[None].to(device).float() / 255), 0.0
        for f in flips:
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                o = _outputs(model(torch.flip(img, f) if f else img))[0]
            p = p + (torch.flip(o, f) if f else o).float().softmax(1)
        out.append(p.argmax(1)[0].byte().cpu().numpy())
    return np.stack(out)


def run(cfg: PdsConfig, model: torch.nn.Module | None = None) -> dict:
    """Train on one draw of one disease and score its test part. Writes <name>.json."""
    seed_all(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [r for r in load_records(cfg.data_root) if r.disease == cfg.disease]
    train, test = split_records(recs, cfg.seed, cfg.dev)
    if cfg.limit:
        train, test = train[: cfg.limit], test[: cfg.limit]
    assert train and test and not {r.image for r in train} & {r.image for r in test}
    x, y = (t.to(device) for t in load_photos(train, cfg.img_size))

    ours = cfg.model == "ours"
    model = (model or build(cfg)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    per_epoch = max(1, len(x) // cfg.batch_size)
    steps = cfg.epochs * per_epoch
    if ours:  # short warm-up, then cosine
        warm = max(1, min(50, steps // 10))
        factor = lambda s: min(1.0, (s + 1) / warm) * (
            0.01 + 0.495 * (1 + np.cos(np.pi * min(1.0, s / steps)))
        )
    else:  # the paper: lower after every epoch
        factor = lambda s: (1 - min(s // per_epoch, cfg.epochs - 1) / cfg.epochs) ** 0.9
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ema = WeightAverage(model, cfg.ema) if ours else None
    weights = torch.tensor([1.0, 3.0, 6.0], device=device)

    t0, losses, skipped = time.time(), [], 0
    for epoch in range(cfg.epochs):
        model.train()
        order, total = torch.randperm(len(x), device=device), 0.0
        for i in range(per_epoch):
            idx = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            bx, by = augment(x[idx].float() / 255, y[idx], strong=ours)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                outs = _outputs(model(normalize(bx)))
            if ours:
                loss = sum(
                    w * (F.cross_entropy(o.float(), by) + soft_dice_loss(o.float(), by))
                    for w, o in zip((1.0, 0.5, 0.5), outs)
                )
            else:
                loss = F.cross_entropy(outs[0].float(), by, weight=weights)
            scaler.scale(loss).backward()
            if ours:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                skipped += 1
            else:
                sched.step()
                if ema:
                    ema.update(model)
            total += loss.item()
        losses.append(total / per_epoch)
        if epoch == 0 or (epoch + 1) % max(1, cfg.epochs // 5) == 0:
            print(
                f"{cfg.name}: epoch {epoch + 1}/{cfg.epochs} loss {losses[-1]:.4f} "
                f"({(time.time() - t0) / (epoch + 1):.1f} s per epoch)",
                flush=True,
            )
    minutes = (time.time() - t0) / 60
    if ema:
        ema.swap(model)

    tx, ty = load_photos(test, cfg.img_size)
    ty = ty.numpy()
    res = {
        "config": asdict(cfg),
        "train_photos": len(train),
        "minutes": minutes,
        "skipped_steps": skipped,
        "loss": losses,
        "test_names": [r.image.name for r in test],
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0,
    }
    for key, flips in (("plain", ((),)), ("mirrored", ((), (3,), (2,), (2, 3)))):
        pred = predict(model, tx, device, flips)
        res[key] = summarize([confusion(p, t) for p, t in zip(pred, ty)])
        if key == "plain":
            for r, p in list(zip(test, pred))[:3]:  # for the example figure
                Image.fromarray(p * 127).save(out / f"{cfg.name}_{r.image.stem}.png")
    if ours or cfg.seed == 0:
        keep = {n for n, p in model.named_parameters() if not p.requires_grad}
        torch.save(
            {k: v for k, v in model.state_dict().items() if k not in keep}, out / f"{cfg.name}.pt"
        )
    tmp = out / f"{cfg.name}.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out / f"{cfg.name}.json")
    p, m = res["plain"], res["mirrored"]
    print(
        f"{cfg.name}: done in {minutes:.1f} min | spots F1 {100 * p['f1']['spots']:.2f} (mirrored "
        f"{100 * m['f1']['spots']:.2f}) | mean of 3 classes {100 * p['f1_mean']:.2f} | skipped "
        f"{skipped} | "
        f"GPU {res['peak_gpu_gb']:.1f} GB",
        flush=True,
    )
    return res


# ------------------------------------------------------------------ all trainings, one per GPU at a time
def run_all(cfgs: list, gpus: int, module: str = "agricl.training.train_pdsnets") -> list[str]:
    """Each training in its own process. Finished ones (<name>.json exists) are skipped. Returns
    failed names."""
    jobs: queue.Queue = queue.Queue()
    for c in cfgs:
        if (Path(c.out_dir) / f"{c.name}.json").exists():
            print(c.name, "already done")
        else:
            jobs.put(c)
    root, failed = str(Path(__file__).resolve().parents[2]), []

    def worker(gpu: int) -> None:
        while True:
            try:
                c = jobs.get_nowait()
            except queue.Empty:
                return
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(gpu) if gpus else "",
                "PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))),
            }
            with subprocess.Popen(
                [sys.executable, "-u", "-m", module, json.dumps(asdict(c))],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            ) as p:
                for line in p.stdout:
                    print(line, end="", flush=True)
            if p.returncode:
                failed.append(c.name)
                print(f"{c.name}: FAILED (exit code {p.returncode})", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed


# ------------------------------------------------------------------ report
def table(out_dir: str | Path, dev: bool = False) -> dict:
    """model -> scores: mean over the diseases for each draw, then mean and spread over the
    draws. In percent."""
    runs: dict = {}
    for f in sorted(Path(out_dir).glob("*.json")):
        r = json.loads(f.read_text())
        if "config" in r and r["config"]["dev"] == dev:
            runs.setdefault(r["config"]["model"], {}).setdefault(r["config"]["seed"], {})[
                r["config"]["disease"]
            ] = r
    out = {}
    for model, seeds in runs.items():
        most = max(len(d) for d in seeds.values())
        full = {
            s: d for s, d in seeds.items() if len(d) == most
        }  # a draw with a missing disease cannot be averaged
        res = {"draws": sorted(full), "diseases": most}
        for key in ("plain", "mirrored"):
            pick = {c: (lambda r, c=c: r[key]["f1"][c]) for c in CLASSES}
            pick |= {
                "mean_of_3": lambda r: r[key]["f1_mean"],
                "spots_per_photo": lambda r: r[key]["spots_f1_per_photo"],
            }
            res[key] = {}
            for c, get in pick.items():
                v = [100 * np.mean([get(r) for r in d.values()]) for d in full.values()]
                res[key][c] = {
                    "mean": float(np.mean(v)),
                    "min": float(min(v)),
                    "max": float(max(v)),
                }
            res[key]["severity_r2"] = float(
                np.mean([r[key]["severity_r2"] for d in full.values() for r in d.values()])
            )
            res[key]["spots_by_disease"] = {
                n: float(100 * np.mean([d[n][key]["f1"]["spots"] for d in full.values()]))
                for n in next(iter(full.values()))
            }
        out[model] = res
    return out


def print_table(res: dict) -> None:
    print(f"{'model':24s} {'background':>10s} {'healthy':>8s} {'spots':>7s} {'mean of 3':>10s}")
    for name, (b, h, s) in PAPER.items():
        print(f"{name:24s} {b:10.2f} {h:8.2f} {s:7.2f} {(b + h + s) / 3:10.2f}")
    for model, r in res.items():
        for key in ("plain", "mirrored"):
            v = r[key]
            print(
                f"{model + ('' if key == 'plain' else ' + mirrored'):24s} "
                f"{v['background']['mean']:10.2f} "
                f"{v['healthy']['mean']:8.2f} {v['spots']['mean']:7.2f} "
                f"{v['mean_of_3']['mean']:10.2f}   spots over the "
                f"draws {v['spots']['min']:.2f} to {v['spots']['max']:.2f} | per photo "
                f"{v['spots_per_photo']['mean']:.2f} | "
                f"severity R2 {v['severity_r2']:.3f} | "
                + ", ".join(f"{d} {s:.2f}" for d, s in v["spots_by_disease"].items())
            )


if __name__ == "__main__":
    run(PdsConfig(**json.loads(sys.argv[1])))
