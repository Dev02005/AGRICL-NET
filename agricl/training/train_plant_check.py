"""Train the plant and health check (notebook 09): MobileNetV3 on whole photos.

One network, one output row: len(LABELS) plant logits + 1 healthy logit.
Loss = cross-entropy on the plant + binary cross-entropy on healthy/diseased.
Training mixes diseased PlantSeg photos with healthy leaves (PlantWild) and
healthy fruit and vegetables (Fruits-360, Fresh and Stale, FruitNet); see
agricl/data/healthy.py. Fruits-360 photos have a plain white background, so in
training most of them are pasted onto a blurred photo or a colour gradient,
which stops the model from learning "white background = healthy".

After training: temperature for the plant scores and an unsupported-plant
threshold (fitted on validation), a healthy threshold (best balanced accuracy on
validation), test metrics per source, then ONNX export and a parity check.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from ..diagnosis.calibration import fit_temperature, softmax, threshold_at_tpr, topk_accuracy
from ..data.healthy import (
    Item,
    cap_items,
    fresh_items,
    fruitnet_items,
    fruits360_items,
    mpd_items,
    plantseg_items,
    plantwild_items,
    summary,
)
from ..data.lesion_dataset import MEAN, STD
from ..models.classifier import MOBILENET_V3, build_classifier
from .common import seed_all
from ..diagnosis.plant_check import LABELS, OTHER

DEFAULT_CAPS = {  # photos per (source, plant, healthy, split)
    "fruits360": {"train": 150, "val": 20, "test": 40},
    "fresh": {"train": 300, "val": 40, "test": 60},
    "fruitnet": {"train": 300, "val": 40, "test": 60},
    "mpd": {"train": 400, "val": 50, "test": 80},
}


@dataclass
class PlantCheckConfig:
    out_dir: str
    plantseg_root: str
    plantwild_root: str = ""
    fruits360_root: str = ""
    fresh_root: str = ""
    fruitnet_root: str = ""
    mpd_root: str = (
        ""  # Multiple Plant Diseases: healthy wheat, rice, cabbage, cauliflower, cucumber leaves
    )
    cache_dir: str = "/tmp/plant-check-cache"  # resized copies of every photo
    model_name: str = MOBILENET_V3
    img_size: int = 224
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 0.02
    warmup_epochs: int = 1
    label_smoothing: float = 0.1
    health_weight: float = 1.0  # weight of the healthy/diseased loss
    composite_p: float = 0.8  # share of Fruits-360 photos pasted onto a new background
    plant_tpr: float = 0.97  # keep 97% of recognised-plant validation photos as recognised
    caps: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_CAPS)))
    workers: int = 4
    amp: bool = True
    limit: int = 0  # >0: at most this many photos per split and source, for a smoke test
    seed: int = 0


# ------------------------------------------------------------------ data
def list_photos(cfg: PlantCheckConfig) -> list[Item]:
    """Every source's photo list, capped per (source, plant, healthy, split). File lists only."""
    items = plantseg_items(cfg.plantseg_root)
    for root, fn in (
        (cfg.plantwild_root, plantwild_items),
        (cfg.fruits360_root, fruits360_items),
        (cfg.fresh_root, fresh_items),
        (cfg.fruitnet_root, fruitnet_items),
        (cfg.mpd_root, mpd_items),
    ):
        if root:
            t0 = time.time()
            found = fn(root)
            print(f"{fn.__name__}: {len(found)} photos from {root} ({time.time() - t0:.0f} s)")
            items += found
    return cap_items(items, cfg.caps, cfg.seed)


def apply_limit(items: list[Item], cfg: PlantCheckConfig) -> list[Item]:
    """Smoke test: at most cfg.limit photos per (split, source)."""
    if not cfg.limit:
        return items
    rng = random.Random(cfg.seed)
    groups: dict = {}
    for it in items:
        groups.setdefault((it.split, it.source), []).append(it)
    return [it for g in groups.values() for it in rng.sample(g, min(len(g), cfg.limit))]


def gather(cfg: PlantCheckConfig) -> list[Item]:
    return apply_limit(list_photos(cfg), cfg)


def _cache_one(it: Item, cache: Path, max_side: int) -> Item | None:
    dst = cache / it.source / (hashlib.md5(str(it.path).encode()).hexdigest()[:16] + ".jpg")
    if not dst.exists():
        try:
            img = ImageOps.exif_transpose(Image.open(it.path)).convert("RGB")
        except Exception:
            return None  # unreadable file: leave it out
        img.thumbnail((max_side, max_side), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=92)
    return replace(it, path=dst)


def cache_items(
    items: list[Item], cache_dir: str, max_side: int = 448, workers: int = 8
) -> list[Item]:
    """Resized copies on local disk (much faster to read each epoch). Unreadable files are
    dropped."""
    cache = Path(cache_dir)
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(lambda it: _cache_one(it, cache, max_side), items))
    kept = [it for it in out if it is not None]
    if len(kept) < len(items):
        print(f"left out {len(items) - len(kept)} unreadable photos")
    return kept


def gradient_background(size: int, rng: random.Random) -> Image.Image:
    a, b = (np.array([rng.randint(0, 255) for _ in range(3)], np.float32) for _ in range(2))
    t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    img = a * (1 - t) + b * t
    img = np.repeat(img, size, axis=1) + np.random.default_rng(rng.randint(0, 2**31)).normal(
        0, 8, (size, size, 3)
    )
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def composite(
    fruit: Image.Image, background: Image.Image | None, size: int, rng: random.Random
) -> Image.Image:
    """Paste a white-background fruit photo onto a blurred photo or a gradient, at a random size
    and place."""
    if background is None:
        bg = gradient_background(size, rng)
    else:
        bg = (
            background.convert("RGB")
            .resize((size, size), Image.BILINEAR)
            .filter(ImageFilter.GaussianBlur(rng.uniform(4, 10)))
        )
    scale = rng.uniform(0.45, 0.95)
    s = max(8, int(size * scale))
    f = fruit.convert("RGB").resize((s, s), Image.BICUBIC)
    a = np.asarray(f, np.int16)
    mask = Image.fromarray(((a.min(axis=2) < 235) * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(1)
    )
    x, y = rng.randint(0, size - s), rng.randint(0, size - s)
    bg.paste(f, (x, y), mask)
    return bg


class PlantHealthDataset(Dataset):
    def __init__(
        self,
        items: list[Item],
        size: int = 224,
        train: bool = False,
        composite_p: float = 0.0,
        backgrounds: list[Path] | None = None,
    ) -> None:
        self.items, self.size, self.train = list(items), size, train
        self.composite_p, self.backgrounds = composite_p, backgrounds or []
        self.label_of = {name: i for i, name in enumerate(LABELS)}
        norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
        if train:
            self.tf = T.Compose(
                [
                    T.RandomResizedCrop(
                        size, scale=(0.4, 1.0), interpolation=InterpolationMode.BICUBIC
                    ),
                    T.RandomHorizontalFlip(),
                    T.RandomVerticalFlip(p=0.2),
                    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
                    *norm,
                    T.RandomErasing(p=0.2, scale=(0.02, 0.12)),
                ]
            )
        else:  # same squash-resize as the app (edge.to_input with bicubic)
            self.tf = T.Compose(
                [T.Resize((size, size), interpolation=InterpolationMode.BICUBIC), *norm]
            )

    def __len__(self) -> int:
        return len(self.items)

    def plant_labels(self) -> np.ndarray:
        return np.array([self.label_of[it.plant] for it in self.items])

    def health_labels(self) -> np.ndarray:
        return np.array([float(it.healthy) for it in self.items], np.float32)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        img = Image.open(it.path).convert("RGB")
        if self.train and it.source == "fruits360":
            rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,))))
            if rng.random() < self.composite_p:
                bg = None
                if self.backgrounds and rng.random() < 0.6:
                    bg = Image.open(rng.choice(self.backgrounds))
                img = composite(img, bg, self.size + 32, rng)
        return {
            "image": self.tf(img),
            "plant": self.label_of[it.plant],
            "healthy": float(it.healthy),
            "idx": i,
        }


def make_sampler(items: list[Item], seed: int) -> WeightedRandomSampler:
    """Healthy and diseased photos get equal total weight; inside each, plants are
    balanced with power 0.5 (rare plants seen more often, but not 10x more)."""
    counts = Counter((it.plant, it.healthy) for it in items)
    w = np.array([counts[(it.plant, it.healthy)] ** -0.5 for it in items])
    healthy = np.array([it.healthy for it in items])
    if healthy.any() and (~healthy).any():
        w[healthy] *= 0.5 / w[healthy].sum()
        w[~healthy] *= 0.5 / w[~healthy].sum()
    return WeightedRandomSampler(
        torch.tensor(w, dtype=torch.double),
        num_samples=len(items),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


# ----------------------------------------------------------------- train
def build_model(cfg: PlantCheckConfig, pretrained: bool = True):
    return build_classifier(len(LABELS) + 1, cfg.model_name, pretrained=pretrained, drop_path=0.05)


def loss_fn(
    out: torch.Tensor, plant: torch.Tensor, healthy: torch.Tensor, cfg: PlantCheckConfig
) -> torch.Tensor:
    return F.cross_entropy(
        out[:, :-1], plant, label_smoothing=cfg.label_smoothing
    ) + cfg.health_weight * F.binary_cross_entropy_with_logits(out[:, -1], healthy)


@torch.no_grad()
def collect(model, items: list[Item], cfg: PlantCheckConfig, device: str):
    """(logits [N, labels+1], plant labels, health labels)."""
    model.eval()
    ds = PlantHealthDataset(items, cfg.img_size, train=False)
    dl = DataLoader(ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=cfg.workers)
    out = []
    for b in dl:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(b["image"].to(device)).float().cpu())
    logits = torch.cat(out).numpy() if out else np.zeros((0, len(LABELS) + 1), np.float32)
    return logits, ds.plant_labels(), ds.health_labels()


def by_split(items: list[Item]) -> dict[str, list[Item]]:
    out: dict[str, list[Item]] = {}
    for it in items:
        out.setdefault(it.split, []).append(it)
    return out


def prepare(cfg: PlantCheckConfig, items: list[Item] | None = None) -> dict[str, list[Item]]:
    """items: an already-gathered list (saves listing every source a second time)."""
    items = gather(cfg) if items is None else items
    print(json.dumps(summary(items), indent=1))
    items = cache_items(items, cfg.cache_dir)
    return by_split(items)


def train(cfg: PlantCheckConfig, splits: dict[str, list[Item]]):
    seed_all(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "labels.json").write_text(json.dumps(list(LABELS), indent=1))

    backgrounds = [it.path for it in splits["train"] if it.source in ("plantseg", "plantwild")]
    train_ds = PlantHealthDataset(
        splits["train"],
        cfg.img_size,
        train=True,
        composite_p=cfg.composite_p,
        backgrounds=backgrounds,
    )
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=make_sampler(splits["train"], cfg.seed),
        num_workers=cfg.workers,
        pin_memory=device == "cuda",
        drop_last=len(train_ds) > cfg.batch_size,
        persistent_workers=cfg.workers > 0,
    )
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps, warm = cfg.epochs * len(loader), cfg.warmup_epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / max(warm, 1)
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device == "cuda")

    start, best, history = 0, -1.0, []
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"resumed after epoch {start}, best val score {best:.4f}")

    for epoch in range(start, cfg.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for i, b in enumerate(loader):
            x = b["image"].to(device, non_blocking=True)
            plant = b["plant"].to(device, non_blocking=True)
            healthy = b["healthy"].float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()
            ):
                logits = model(x).float()
            loss = loss_fn(logits, plant, healthy, cfg)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            n += 1
            if i % 100 == 0:
                print(f"  epoch {epoch + 1} step {i}/{len(loader)} loss {loss.item():.4f}")

        lv, pv, hv = collect(model, splits["val"], cfg, device)
        plant_acc = topk_accuracy(lv[:, :-1], pv, 1)
        health_acc = balanced_accuracy(lv[:, -1] > 0, hv > 0.5)
        rec = {
            "epoch": epoch + 1,
            "train_loss": total / max(n, 1),
            "minutes": (time.time() - t0) / 60,
            "val_plant_top1": plant_acc,
            "val_health_balanced_acc": health_acc,
            "val_score": (plant_acc + health_acc) / 2,
        }
        history.append(rec)
        print(json.dumps(rec))
        if rec["val_score"] > best:
            best = rec["val_score"]
            torch.save(model.state_dict(), out / "best.pt")
            print(f"  new best val score {best:.4f}")
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "history": history,
            },
            last,
        )
        (out / "history.json").write_text(json.dumps(history, indent=2))
    return model


# ------------------------------------------------------------- evaluate
def balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    parts = [float((pred[truth == c] == c).mean()) for c in (True, False) if (truth == c).any()]
    return float(np.mean(parts)) if parts else float("nan")


def best_health_threshold(p_healthy: np.ndarray, truth: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [balanced_accuracy(p_healthy >= t, truth) for t in grid]
    return float(grid[int(np.argmax(scores))])


def group_report(logits, plant_y, health_y, items, t, plant_thr, health_thr) -> dict:
    """Metrics for one group of test photos (one source and split)."""
    if len(items) == 0:
        return {"photos": 0}
    probs = softmax(logits[:, :-1], t)
    pred, conf = probs.argmax(1), probs.max(1)
    other = LABELS.index(OTHER)
    recognised = (pred != other) & (conf >= plant_thr)
    p_healthy = 1 / (1 + np.exp(-logits[:, -1]))
    called_healthy = p_healthy >= health_thr
    healthy = health_y > 0.5
    rep = {
        "photos": len(items),
        "plant_top1": float((pred == plant_y).mean()),
        "plant_top3": topk_accuracy(logits[:, :-1], plant_y, 3),
        "called_healthy": float(called_healthy.mean()),
        "health_correct": float((called_healthy == healthy).mean()),
    }
    known = plant_y != other
    if known.any():
        rep["recognised_and_right"] = float((recognised & (pred == plant_y))[known].mean())
        rep["called_unsupported"] = float((~recognised)[known].mean())
    if (~known).any():
        rep["other_called_unsupported"] = float((~recognised)[~known].mean())
    return rep


def final_report(cfg: PlantCheckConfig, splits: dict[str, list[Item]], model=None) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    if model is None:
        model = build_model(cfg, pretrained=False)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    other = LABELS.index(OTHER)

    lv, pv, hv = collect(model, splits["val"], cfg, device)
    t = fit_temperature(lv[:, :-1], pv)
    pval = softmax(lv[:, :-1], t)
    known = (pv != other) & (pval.argmax(1) == pv)  # recognised-plant photos the model gets right
    plant_thr = threshold_at_tpr(pval.max(1)[known], cfg.plant_tpr) if known.any() else 0.0
    health_thr = best_health_threshold(1 / (1 + np.exp(-lv[:, -1])), hv > 0.5)
    settings = {
        "labels": list(LABELS),
        "img_size": cfg.img_size,
        "temperature": t,
        "plant_threshold": plant_thr,
        "healthy_threshold": health_thr,
    }
    (out / "plant_check.json").write_text(json.dumps(settings, indent=2))

    results = {"settings": settings, "groups": {}, "per_plant": {}}
    all_test = []
    for split in ("test", "unseen"):
        for source in sorted({it.source for it in splits.get(split, [])}):
            items = [it for it in splits[split] if it.source == source]
            lt, pt, ht = collect(model, items, cfg, device)
            results["groups"][f"{split}/{source}"] = group_report(
                lt, pt, ht, items, t, plant_thr, health_thr
            )
            if split == "test":
                all_test.append((lt, pt, ht))
    if all_test:
        lt = np.concatenate([a[0] for a in all_test])
        pt = np.concatenate([a[1] for a in all_test])
        ht = np.concatenate([a[2] for a in all_test])
        results["test_all"] = group_report(
            lt, pt, ht, list(range(len(pt))), t, plant_thr, health_thr
        )
        pred = softmax(lt[:, :-1], t).argmax(1)
        for c, name in enumerate(LABELS):
            m = pt == c
            if m.any():
                results["per_plant"][name] = {
                    "photos": int(m.sum()),
                    "plant_top1": float((pred[m] == c).mean()),
                }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


def export(cfg: PlantCheckConfig, bundle_dir: str | Path, model=None) -> Path:
    """plant_check.onnx + plant_check.json into bundle_dir, and a check that ONNX matches
    PyTorch."""
    from .edge_train import export_onnx

    out, bundle = Path(cfg.out_dir), Path(bundle_dir)
    bundle.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = build_model(cfg, pretrained=False)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    path = export_onnx(model, bundle / "plant_check.onnx", cfg.img_size)
    (bundle / "plant_check.json").write_text((out / "plant_check.json").read_text())

    import onnxruntime as ort

    x = torch.randn(2, 3, cfg.img_size, cfg.img_size)
    with torch.no_grad():
        ref = model.eval().cpu()(x).numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"input": x.numpy()}
    )[0]
    diff = float(np.abs(ref - got).max())
    print(f"ONNX {path.stat().st_size / 2**20:.1f} MB, max difference from PyTorch {diff:.2e}")
    assert diff < 1e-3, "ONNX output differs from PyTorch"
    return path
