"""Second training stage for the lesion model (notebook 10): better on small, scattered lesions.

Changes against train_lesion (notebook 01):
  - 512 px input instead of 352, so small spots keep more pixels
  - starts from notebook 01's best.pt instead of the plain SAM2 encoder
  - photos with small lesions are drawn more often
  - healthy photos join training with an empty mask ("nothing to mark here")
  - Dice loss added to the structure loss
  - half of the photos are zoomed in on a part with a lesion, so small spots are also seen large
  - the scored and saved weights are a running average (EMA), which is steadier than the last step
  - FlipAverage + best_threshold: average over mirrored copies, cut-off chosen on validation photos
The test photos and the Dice formula are the same as in notebook 01, and compare() scores the old and
the new model side by side. Healthy photos are reported on their own and never enter a Dice average
(an empty mask on a healthy photo would count as a perfect 1.0).
The three held-out diseases stay out of training, validation and model selection.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import ColorJitter, InterpolationMode

from ..data.healthy import Item
from ..data.lesion_dataset import MEAN, STD, preprocess
from ..data.plantseg import (
    Record,
    load_image,
    load_lesion_mask,
    load_records,
    open_photo,
    split_seen_unseen,
)
from ..evaluation.metrics import dice
from ..models.sam2unet import LesionSAM2UNet, structure_loss
from .common import seed_all
from .train_lesion import _as_tuple, _load_trainable, _trainable_state, evaluate, predict_mask

MAX_SKIPPED = 30  # skipped steps in a row before training stops: the GPU number range should settle long before
SIZE_GROUPS = (
    (0.0, 5.0),
    (5.0, 15.0),
    (15.0, 30.0),
    (30.0, 100.01),
)  # lesion share of the photo, percent


@dataclass
class V2Config:
    data_root: str
    out_dir: str
    repo_dir: str = ""
    size: str = "l"
    checkpoint: str | None = None  # sam2_hiera_*.pt
    warm_start: str = ""  # notebook 01's best.pt
    img_size: int = 512  # multiple of 32
    batch_size: int = 4
    epochs: int = 20
    lr: float = 5e-4  # half of notebook 01: the model is already trained
    weight_decay: float = 5e-4
    dice_weight: float = 1.0
    small_power: float = (
        0.5  # 0: every photo equally often; 0.5: a 1% lesion 5 times as often as a 25% one
    )
    healthy_share: float = 0.2  # share of healthy photos in each epoch
    zoom_p: float = 0.5  # share of photos zoomed in on a part
    zoom_min: float = 0.4  # smallest part: 40% of the width and height
    ema: float = 0.999  # running average of the weights; 0 turns it off
    max_hours: float = 8.0  # stop cleanly after the epoch that passes this
    part_epochs: int = 0  # >0: train() returns after this many epochs, see train_in_parts()
    workers: int = 4
    amp: bool = True
    limit: int = 0  # >0: at most this many photos per split, for a smoke test
    seed: int = 0


# ------------------------------------------------------------------ data
def build_splits(cfg: V2Config, healthy: list[Item] = ()) -> dict:
    seen, unseen = split_seen_unseen(load_records(cfg.data_root))
    names = (("train", "train"), ("val", "val"), ("test_seen", "test"))
    splits = {s: [r for r in seen if r.split == n] for s, n in names}
    splits["unseen"] = unseen
    for s in ("train", "val", "test"):
        splits[f"healthy_{s}"] = [it.path for it in healthy if it.healthy and it.split == s]
    if cfg.limit:
        rng = random.Random(cfg.seed)
        splits = {k: rng.sample(v, min(len(v), cfg.limit)) for k, v in splits.items()}
    return splits


def sample_weights(
    lesion_ratios,
    n_healthy: int,
    small_power: float = 0.5,
    healthy_share: float = 0.2,
    floor: float = 0.01,
) -> np.ndarray:
    """Draw weight per photo: diseased photos first (smaller lesion = drawn more often, lesions below
    `floor` count as `floor`), then n_healthy healthy ones that together get healthy_share."""
    d = np.maximum(np.asarray(lesion_ratios, float), floor) ** -small_power
    if n_healthy == 0:
        return d / d.sum()
    h = np.full(n_healthy, healthy_share / n_healthy)
    return np.concatenate([d / d.sum() * (1 - healthy_share), h])


def zoom_box(mask: np.ndarray, zoom_min: float) -> tuple[int, int, int, int]:
    """(top, left, height, width) of a random part of the photo, around a random lesion pixel if
    there is one."""
    h, w = mask.shape
    s = random.uniform(zoom_min, 1.0)
    ch, cw = max(1, round(h * s)), max(1, round(w * s))
    spots = np.flatnonzero(mask)
    if len(spots):
        y, x = divmod(int(spots[random.randrange(len(spots))]), w)
        top, left = y - random.randrange(ch), x - random.randrange(cw)
    else:
        top, left = random.randint(0, h - ch), random.randint(0, w - cw)
    return min(max(top, 0), h - ch), min(max(left, 0), w - cw), ch, cw


class MixedLesionDataset(Dataset):
    """PlantSeg records followed by healthy photos (empty mask), augmented as in notebook 01 plus
    zooming in."""

    def __init__(
        self,
        records: list[Record],
        healthy: list[Path],
        size: int,
        zoom_p: float = 0.0,
        zoom_min: float = 0.4,
    ) -> None:
        self.zoom_p, self.zoom_min = zoom_p, zoom_min
        self.records, self.healthy, self.size = list(records), list(healthy), size
        self.jitter = ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2, hue=0.05)

    def __len__(self) -> int:
        return len(self.records) + len(self.healthy)

    def __getitem__(self, i: int) -> dict:
        s = self.size
        if i < len(self.records):
            r = self.records[i]
            img, mask = load_image(r), Image.fromarray(load_lesion_mask(r) * 255)
        else:
            img = open_photo(self.healthy[i - len(self.records)])
            mask = Image.new("L", img.size, 0)
        if random.random() < self.zoom_p:
            box = zoom_box(np.asarray(mask), self.zoom_min)
            img, mask = TF.crop(img, *box), TF.crop(mask, *box)
        img = TF.resize(img, [s, s], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [s, s], interpolation=InterpolationMode.NEAREST)
        if random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        if random.random() < 0.5:
            img, mask = TF.vflip(img), TF.vflip(mask)
        k = random.randint(0, 3)
        if k:
            img, mask = img.rotate(90 * k), mask.rotate(90 * k)
        x = TF.normalize(TF.to_tensor(self.jitter(img)), MEAN, STD)
        return {
            "image": x,
            "mask": torch.from_numpy((np.array(mask) > 127).astype(np.float32))[None],
        }


# ------------------------------------------------------------------ loss
def dice_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - soft Dice, averaged over the photos that have a lesion. Healthy photos are left to the
    structure loss: their Dice is 0 or 1 whatever the model does."""
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    has = mask.sum(dim=dims) > 0
    if not has.any():
        return logits.sum() * 0.0
    d = (2 * (p * mask).sum(dim=dims) + 1) / (p.sum(dim=dims) + mask.sum(dim=dims) + 1)
    return (1 - d)[has].mean()


def total_loss(outs, mask: torch.Tensor, dice_weight: float = 1.0) -> torch.Tensor:
    return sum(
        structure_loss(o.float(), mask) + dice_weight * dice_loss(o.float(), mask) for o in outs
    )


# ------------------------------------------------------------------ helpers for a steadier model
class WeightAverage:
    """Running average of the trained weights (EMA). swap() exchanges it with the model's own
    weights."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay, self.steps = decay, 0
        self.avg = {k: v.detach().clone() for k, v in self._live(model).items()}

    @staticmethod
    def _live(model) -> dict:
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        return {k: v for k, v in model.state_dict().items() if k not in frozen}

    @torch.no_grad()
    def update(self, model) -> None:
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))  # follows quickly at the start
        for k, v in self._live(model).items():
            if v.dtype.is_floating_point:
                self.avg[k].lerp_(v, 1 - d)
            else:
                self.avg[k].copy_(v)

    @torch.no_grad()
    def swap(self, model) -> None:
        for k, v in self._live(model).items():
            tmp = v.clone()
            v.copy_(self.avg[k])
            self.avg[k].copy_(tmp)


class FlipAverage(torch.nn.Module):
    """Averages the model's answer over the photo and its mirrored copies. Subtracting the threshold's logit
    makes the usual cut-off of 0.5 act like `threshold`, so evaluate() and predict_mask() work unchanged.
    """

    def __init__(
        self, model: torch.nn.Module, threshold: float = 0.5, flips=((), (3,), (2,))
    ) -> None:
        super().__init__()
        self.model, self.flips = model, flips
        self.shift = math.log(threshold / (1 - threshold))

    def forward(self, x):
        p = 0.0
        for f in self.flips:
            out = _as_tuple(self.model(torch.flip(x, f) if f else x))[0].float()
            p = p + torch.sigmoid(torch.flip(out, f) if f else out)
        return torch.logit((p / len(self.flips)).clamp(1e-6, 1 - 1e-6)) - self.shift


@torch.no_grad()
def best_threshold(
    model,
    records,
    img_size: int,
    device: str,
    tries=(0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85),
) -> tuple[float, float]:
    """(cut-off with the best mean Dice, that Dice). Use validation photos only, never the test
    photos."""
    model.to(device).eval()
    scores = np.zeros((len(records), len(tries)))
    for i, r in enumerate(records):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out = _as_tuple(model(preprocess(load_image(r), img_size).to(device)))[0]
        p = torch.sigmoid(out.float())[0, 0].cpu().numpy()
        gt = np.asarray(Image.fromarray(load_lesion_mask(r)).resize(p.shape[::-1], Image.NEAREST))
        scores[i] = [dice(p > t, gt) for t in tries]
    k = int(scores.mean(0).argmax())
    return float(tries[k]), float(scores.mean(0)[k])


# ------------------------------------------------------------------ training
def load_model(cfg: V2Config, state_path: str | Path | None = None) -> torch.nn.Module:
    model = LesionSAM2UNet(cfg.repo_dir, cfg.size, cfg.checkpoint)
    if state_path:
        _load_trainable(model, torch.load(state_path, map_location="cpu", weights_only=True))
    return model


@torch.no_grad()
def healthy_marked(model, paths: list[Path], img_size: int, device: str) -> list[float]:
    """Percent of each healthy photo that the model wrongly marks as lesion (best: 0)."""
    model.eval()
    return [
        100.0 * float(predict_mask(model, open_photo(p), img_size, device).mean()) for p in paths
    ]


def ram_gb() -> float | None:
    """Memory of this process and its data workers, in GB (None without psutil)."""
    try:
        import psutil
    except ImportError:
        return None
    me, total = psutil.Process(), 0
    for p in [me, *me.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass  # a worker that just ended
    return round(total / 2**30, 2)


def train(cfg: V2Config, splits: dict, model: torch.nn.Module | None = None) -> torch.nn.Module:
    seed_all(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print({k: len(v) for k, v in splits.items()})

    model = model or load_model(cfg, cfg.warm_start or None)
    model.to(device)
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    params = [p for p in model.parameters() if p.requires_grad]
    ds = MixedLesionDataset(
        splits["train"], splits["healthy_train"], cfg.img_size, cfg.zoom_p, cfg.zoom_min
    )
    w = sample_weights(
        [r.lesion_ratio for r in splits["train"]],
        len(splits["healthy_train"]),
        cfg.small_power,
        cfg.healthy_share,
    )
    n_healthy_share = cfg.healthy_share if splits["healthy_train"] else 0.0
    draws = max(
        cfg.batch_size, round(len(splits["train"]) / (1 - n_healthy_share))
    )  # as many diseased draws as photos
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        sampler=WeightedRandomSampler(torch.from_numpy(w), draws),
        num_workers=cfg.workers,
        pin_memory=device == "cuda",
        drop_last=True,
        persistent_workers=cfg.workers > 0,
    )
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps, warm = cfg.epochs * len(loader), max(1, min(200, len(loader)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm)
        * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device == "cuda")

    ema = WeightAverage(model, cfg.ema) if cfg.ema else None
    start, best, history = 0, -1.0, []
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        _load_trainable(model, ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema:
            ema.avg = {k: v.to(device) for k, v in ck["ema"].items()}
            ema.steps = ck["ema_steps"]
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        seed_all(cfg.seed + start)  # or every resumed part would draw the same photos again
        print(f"resumed after epoch {start}, best val dice {best:.4f}")
    else:  # epoch 0: the warm-started model itself, so "best" can never be worse than where we began
        val, _ = evaluate(model, splits["val"], cfg.img_size, device, full_res=False)
        best = val["mean_dice"]
        history.append({"epoch": 0, "val_mean_dice": best})
        torch.save(_trainable_state(model), out / "best.pt")
        print(f"before training: val dice {best:.4f} at {cfg.img_size} px")

    t_run, stuck = time.time(), 0
    for epoch in range(start, cfg.epochs):
        model.train()
        t0, total, n, skipped = time.time(), 0.0, 0, 0
        for i, batch in enumerate(loader):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()
            ):
                outs = _as_tuple(net(x))
            loss = total_loss(outs, y, cfg.dice_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if (
                scaler.get_scale() < before
            ):  # numbers too large for half precision: this step changed nothing
                skipped, stuck = skipped + 1, stuck + 1
                if stuck >= MAX_SKIPPED:
                    raise RuntimeError(
                        f"{stuck} training steps in a row were skipped: the model is not learning"
                    )
            else:
                stuck = 0
                sched.step()
                if ema:
                    ema.update(model)
            total, n = total + loss.item(), n + 1
            if i % 200 == 0:
                print(f"  epoch {epoch + 1} step {i}/{len(loader)} loss {loss.item():.4f}")
        train_min, ram_train = (time.time() - t0) / 60, ram_gb()
        if ema:  # score and save the averaged weights
            ema.swap(model)
        val, _ = evaluate(model, splits["val"], cfg.img_size, device, full_res=False)
        marked = healthy_marked(model, splits["healthy_val"][:200], cfg.img_size, device)
        rec = {
            "epoch": epoch + 1,
            "train_loss": total / max(n, 1),
            "seconds_per_step": 60 * train_min / max(n, 1),
            "skipped_steps": skipped,
            "minutes": (time.time() - t0) / 60,
            "val_mean_dice": val["mean_dice"],
            "val_mean_iou": val["mean_iou"],
            "val_healthy_marked": float(np.mean(marked)) if marked else None,
            "ram_gb_after_training": ram_train,
            "ram_gb_after_validation": ram_gb(),
        }
        history.append(rec)
        print(json.dumps(rec))
        if val["mean_dice"] > best:
            best = val["mean_dice"]
            torch.save(_trainable_state(model), out / "best.pt")
            print(f"  new best val dice {best:.4f}")
        if ema:  # back to the training weights
            ema.swap(model)
        tmp = (
            out / "last.tmp"
        )  # written next to last.pt and then swapped in, so a crash cannot leave half a file
        torch.save(
            {
                "model": _trainable_state(model),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "history": history,
                "ema": {k: v.cpu() for k, v in ema.avg.items()} if ema else {},
                "ema_steps": ema.steps if ema else 0,
            },
            tmp,
        )
        os.replace(tmp, last)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if (time.time() - t_run) / 3600 > cfg.max_hours:
            print(
                f"stopped after epoch {epoch + 1}: over {cfg.max_hours} hours (attach this output "
                "to continue)"
            )
            break
        if cfg.part_epochs and epoch + 1 - start >= cfg.part_epochs:
            break
    return model


# ------------------------------------------------------------------ fresh processes
# The first full run on Kaggle was stopped in epoch 11 because the computer's memory was full. A process gives
# all its memory back when it ends, so training runs a few epochs per process and each model is scored in its own.
def _run_job(path: str) -> None:
    job, kwargs = pickle.loads(Path(path).read_bytes())
    {"train": train, "score": score}[job](**kwargs)


def _fresh(job: str, out_dir: str | Path, **kwargs) -> int:
    """Run train() or score() in a new process, show what it prints, return its exit code."""
    path = Path(out_dir) / f"{job}_job.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps((job, kwargs)))
    root = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))),
    }
    cmd = [
        sys.executable,
        "-u",
        "-c",
        "import sys; from agricl.training.train_lesion_v2 import _run_job; _run_job(sys.argv[1])",
        str(path),
    ]
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    path.unlink()
    return p.returncode


def _epochs_done(out_dir: str | Path) -> int:
    h = Path(out_dir) / "history.json"
    return json.loads(h.read_text())[-1]["epoch"] if h.exists() else 0


def train_in_parts(cfg: V2Config, splits: dict, part_epochs: int = 3) -> None:
    """train() with a fresh process every part_epochs epochs. A part that is killed is continued from its last
    finished epoch; a part that fails before finishing one stops the run."""
    t0, done = time.time(), _epochs_done(cfg.out_dir)
    while done < cfg.epochs and (time.time() - t0) / 3600 <= cfg.max_hours:
        rc = _fresh("train", cfg.out_dir, cfg=replace(cfg, part_epochs=part_epochs), splits=splits)
        before, done = done, _epochs_done(cfg.out_dir)
        if done <= before:
            raise RuntimeError(
                f"training stopped in epoch {before + 1} (exit code {rc}), see the messages above"
            )
        if rc:
            print(f"this part ended early (exit code {rc}): continuing after epoch {done}")


def score(
    cfg: V2Config, splits: dict, name: str, weights: str, size: int, copied: set[str] = frozenset()
) -> None:
    """Score one model plainly (name) and with mirrored copies + chosen cut-off (name_flips) into
    results.json."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg, weights)
    compare(cfg, splits, {name: (model, size)}, copied)
    t, d = best_threshold(FlipAverage(model), splits["val"], size, device)
    print(f"{name}: cut-off {t} chosen on validation photos (Dice {d:.3f})")
    compare(cfg, splits, {f"{name}_flips": (FlipAverage(model, t), size)}, copied)
    print("memory in use, GB:", ram_gb())


def score_fresh(
    cfg: V2Config, splits: dict, name: str, weights: str, size: int, copied: set[str] = frozenset()
) -> dict:
    """score() in its own process. Returns everything in results.json so far."""
    rc = _fresh(
        "score",
        cfg.out_dir,
        cfg=cfg,
        splits=splits,
        name=name,
        weights=str(weights),
        size=size,
        copied=set(copied),
    )
    if rc:
        raise RuntimeError(f"scoring {name} failed (exit code {rc}), see the messages above")
    return json.loads((Path(cfg.out_dir) / "results.json").read_text())


# ------------------------------------------------------------------ comparison
def dice_report(rows: list[dict]) -> dict:
    """Dice in several views from evaluate()'s rows (shares in percent of the photo).

    mean_dice: average over photos, lesion pixels only (the number in all our documents).
    pooled_dice: all photos' pixels together (each photo weighs the same).
    with_background: average of lesion and background Dice, as in papers that average over classes.
    """
    if not rows:
        return {"images": 0}
    d = np.array([r["dice"] for r in rows])
    t = np.array([r["true_share"] for r in rows]) / 100
    p = np.array([r["pred_share"] for r in rows]) / 100
    inter = d * (t + p) / 2
    bg = 2 * (1 - t - p + inter) / np.maximum(2 - t - p, 1e-9)
    groups = {}
    for a, b in SIZE_GROUPS:
        m = (100 * t >= a) & (100 * t < b)
        if m.any():
            groups[f"{a:g}-{min(b, 100):g}%"] = {
                "images": int(m.sum()),
                "mean_dice": float(d[m].mean()),
            }
    return {
        "images": len(rows),
        "mean_dice": float(d.mean()),
        "median_dice": float(np.median(d)),
        "below_half": float((d < 0.5).mean()),
        "pooled_dice": float(2 * inter.sum() / max((t + p).sum(), 1e-9)),
        "background_dice": float(bg.mean()),
        "with_background": float((bg.mean() + d.mean()) / 2),
        "by_lesion_size": groups,
    }


def compare(
    cfg: V2Config,
    splits: dict,
    models: dict[str, tuple[torch.nn.Module, int]],
    copied: set[str] = frozenset(),
) -> dict:
    """models: name -> (model, input size). Same photos, full resolution, for every model.
    copied: test photos that notebook 01 also had in training; "<split>_no_copies" leaves them out.
    Models already in results.json under another name are kept."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    done = out / "results.json"
    results = json.loads(done.read_text()) if done.exists() else {}
    for name, (model, size) in models.items():
        model.to(device)
        res = {}
        for split in ("test_seen", "unseen"):
            _, rows = evaluate(model, splits[split], size, device, full_res=True)
            res[split] = dice_report(rows)
            if copied:
                res[f"{split}_no_copies"] = dice_report(
                    [r for r in rows if r["image"] not in copied]
                )
            (out / f"{name}_{split}_rows.json").write_text(json.dumps(rows))
        marked = np.array(healthy_marked(model, splits["healthy_test"], size, device))
        if len(marked):
            res["healthy_test"] = {
                "images": len(marked),
                "mean_marked_percent": float(marked.mean()),
                "photos_over_5_percent": float((marked > 5).mean()),
            }
        results[name] = res
        print(name, json.dumps(res))
        model.to("cpu")
        done.write_text(json.dumps(results, indent=2))
    return results
