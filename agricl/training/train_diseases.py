"""A stronger disease model, tested like base paper 2 (PlantHealthNet, notebook 14).

The paper (Iqbal, IEEE Access 13, 2025, 101160-101176) names 115 PlantSeg diseases with a Swin Transformer: 85.6%
top-1, 96.2% top-5. The model gets the whole photo. It then finds the disease with a box (DETR) and marks it inside
the box (SAM2-UNet): Dice 94.7. How that Dice was measured, and which Swin size was used, is not said.

Our earlier 78.9% (notebook 03) was measured on a crop around the TRUE lesions, which a real user cannot give. So
every model is scored on several views of each test photo:
  whole     the whole photo, as in the paper: only this may be compared with 85.6
  own       a crop around the lesions that our own lesion model finds
  both      average of whole and own: what our system can really do
  true      a crop around the true lesions, only to compare with the old 78.9

Jobs, each in its own process:
  boxes     lesion model of notebook 10: the own crops, and Dice inside boxes (see box_dice)
  old       notebook 03's Swin-T, scored again in all views
  control   Swin-T, 224 px, whole photos, plain training: shows how hard our test is
  fair      Swin-B, 384 px, all 115 diseases, PlantSeg photos only: the same task as the paper
  main      Swin-B, 384 px, our 112 diseases, plus diseased PlantWild photos: may teach the app model later

fair and control learn the three held-out diseases, so they must never be used in the app or for unseen-disease
results. Copies of test and validation photos were removed from training (notebook 11 and prepare() here).
Settings were fixed before any test photo was scored; always the averaged weights after the last epoch. dev=True (the
short test) scores validation photos instead of test photos.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from ..diagnosis.calibration import macro_f1, softmax, topk_accuracy
from ..data.combined import Photo, find_duplicates, fingerprint, is_held_out, load_rows
from ..data.lesion_dataset import MEAN, STD
from ..data.plantseg import UNSEEN_DISEASES, open_photo
from ..evaluation.metrics import dice
from ..models.classifier import SWIN_T, build_classifier
from ..diagnosis.plant_check import plant_of_disease
from ..diagnosis.roi import roi_box
from ..diagnosis.severity import lesion_boxes
from .train_lesion import predict_mask
from .common import seed_all
from .train_lesion_v2 import WeightAverage, dice_report, ram_gb

PAPER = {"top1": 85.6, "top5": 96.2, "dice": 94.7}
SWIN_B = "swin_base_patch4_window12_384.ms_in22k_ft_in1k"
VIEWS = ("whole", "own", "true")


@dataclass
class DiseaseConfig:
    data: str  # samples.json written by prepare()
    out_dir: str
    job: str = "fair"  # boxes, old, control, fair or main
    dev: bool = False
    net: str = SWIN_B
    img_size: int = 384
    batch_size: int = 8
    accumulate: int = 2  # weights change once per batch_size * accumulate photos
    epochs: int = 20
    draws: int = 0  # photos per epoch; 0: as many as there are training photos
    lr: float = 1e-4
    layer_decay: float = 0.85  # early layers learn more slowly; 1: all the same
    weight_decay: float = 0.05
    drop_path: float = 0.2
    crop_share: float = 0.5  # share of training photos shown as a crop around the lesions
    mix_share: float = 0.5  # share of batches in which photos are blended or pasted into each other
    ema: float = 0.9995
    label_smoothing: float = 0.1
    balance_power: float = 0.5
    workers: int = 2
    part_epochs: int = 4  # a new process after this many epochs, so memory cannot fill up
    weights: str = ""  # old: notebook 03's best.pt
    shard: int = 0  # boxes: this part of the photos ...
    shards: int = 1  # ... out of this many
    lesion: dict | None = None  # boxes: repo_dir, size, checkpoint, weights, img_size
    seed: int = 0

    @property
    def name(self) -> str:
        return (
            self.job
            + (f"_{self.shard}" if self.job == "boxes" else "")
            + ("_dev" if self.dev else "")
        )


CONTROL = dict(
    net=SWIN_T,
    img_size=224,
    batch_size=32,
    accumulate=1,
    epochs=30,
    layer_decay=1.0,
    drop_path=0.1,
    crop_share=0.0,
    mix_share=0.0,
    ema=0.0,
)
MAIN = dict(epochs=14, draws=9000)


# ------------------------------------------------------------------ photos
def same_name(name: str) -> str:
    """One spelling for a disease in PlantSeg and PlantWild."""
    n = re.sub(r"\(.*?\)", " ", name.lower().replace("_", " ").replace("-", " "))
    return " ".join(n.split())


def plantwild_classes(folders: list[str], diseases: list[str]) -> dict[str, str]:
    """PlantWild folder -> PlantSeg disease, for equal names only. Held-out diseases are never
    matched."""
    known = {same_name(d): d for d in diseases if d.lower() not in UNSEEN_DISEASES}
    out = {}
    for f in folders:
        d = known.get(same_name(f))
        if d and not is_held_out(plant_of_disease(d) or "", f):
            out[f] = d
    return out


def prepare(
    root: str | Path,
    out: str | Path,
    plantwild: str | Path | None = None,
    cache: str | Path = "",
    max_side: int = 1024,
    workers: int = 8,
) -> dict:
    """List every photo once in samples.json.

    Training photos get smaller copies in `cache`; the others stay as they are.

    The combined dataset keeps the held-out diseases apart ("unseen"). Here they get their PlantSeg split back (it is
    in source_file), and training photos with a copy in another part are dropped, as notebook 11 did for the rest.
    """
    root, cache = Path(root), Path(cache or Path(out).parent / "small")
    samples, photos = [], []
    for r in load_rows(root):
        if r["source"] != "plantseg":
            continue
        held = r["split"] == "unseen"
        split = r["source_file"].split("/")[0] if held else r["split"]
        assert split in ("train", "val", "test"), r["source_file"]
        samples.append(
            {
                "name": Path(r["image"]).name,
                "image": str(root / r["image"]),
                "mask": str(root / r["mask"]),
                "disease": r["disease"],
                "split": split,
                "held": held,
                "source": "plantseg",
                "copied": r["copy_removed"] == "1",
            }
        )
        photos.append(Photo(root / r["image"], r["plant"], r["disease"], False, split, "plantseg"))
    found = {}
    if plantwild:
        base = Path(plantwild) / "images"
        folders = sorted(p.name for p in base.iterdir() if p.is_dir())
        found = plantwild_classes(folders, sorted({s["disease"] for s in samples}))
        for folder, disease in found.items():
            for p in sorted((base / folder).iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    samples.append(
                        {
                            "name": f"pw_{len(samples):05d}.jpg",
                            "image": str(p),
                            "mask": "",
                            "disease": disease,
                            "split": "train",
                            "held": False,
                            "source": "plantwild",
                            "copied": False,
                        }
                    )
                    photos.append(
                        Photo(
                            p, plant_of_disease(disease) or "", disease, False, "train", "plantwild"
                        )
                    )

    def look(p: Photo):
        try:
            return fingerprint(open_photo(p.path))
        except Exception:
            return None  # unreadable file

    def small(s: dict) -> dict:
        if s["split"] != "train":
            return s
        dst = {
            k: cache / k / (Path(s["name"]).stem + e)
            for k, e in (("image", ".jpg"), ("mask", ".png"))
        }
        if not dst["image"].exists():
            img = open_photo(s["image"])
            img.thumbnail((max_side, max_side), Image.BICUBIC)
            if s["mask"]:
                Image.open(s["mask"]).resize(img.size, Image.NEAREST).save(dst["mask"])
            img.save(dst["image"], quality=92)
        return s | {"image": str(dst["image"]), "mask": str(dst["mask"]) if s["mask"] else ""}

    for k in ("image", "mask"):
        (cache / k).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        prints = list(ex.map(look, photos))
        ok = [i for i, x in enumerate(prints) if x is not None]
        gone = find_duplicates([photos[i] for i in ok], np.stack([prints[i] for i in ok]))
        why = Counter(
            f"{photos[ok[i]].source} {photos[ok[i]].split} photo, copy in {photos[ok[j]].split}"
            for i, j in gone.items()
        )
        # only training photos are ever dropped: the validation and test parts stay complete
        keep = [i for k, i in enumerate(ok) if k not in gone or samples[i]["split"] != "train"]
        samples = list(ex.map(small, [samples[i] for i in keep]))
    Path(out).write_text(json.dumps(samples))
    return {
        "photos": len(samples),
        "unreadable": len(photos) - len(ok),
        "copies": dict(sorted(why.items())),
        "parts": dict(
            sorted(
                Counter(
                    f"{s['source']} {s['split']}" + (" (held-out disease)" if s["held"] else "")
                    for s in samples
                ).items()
            )
        ),
        "plantwild_diseases": len(set(found.values())),
        "matched": found,
    }


def task(samples: list[dict], job: str) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    """(training, validation, test, disease names) of a job. fair and control: 115 diseases and
    PlantSeg photos only."""
    paper = job in ("fair", "control")
    s = [x for x in samples if x["source"] == "plantseg" or not paper]
    s = [x for x in s if paper or not x["held"]]
    names = sorted({x["disease"] for x in s})
    return *([x for x in s if x["split"] == p] for p in ("train", "val", "test")), names


def read_mask(s: dict) -> np.ndarray:
    return (np.asarray(Image.open(s["mask"])) > 0).astype(np.uint8)


class TrainPhotos(Dataset):
    """Half of the photos as a crop around the lesions, the others nearly whole; flips, colours,
    a patch erased."""

    def __init__(self, samples: list[dict], names: list[str], size: int, crop_share: float) -> None:
        self.samples, self.crop_share = samples, crop_share
        self.y = [names.index(s["disease"]) for s in samples]
        self.tf = T.Compose(
            [
                T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
                T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s, rng = self.samples[i], np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        img = open_photo(s["image"])
        w, h = img.size
        crop = rng.random() < self.crop_share
        if crop and s["mask"]:
            box = roi_box(read_mask(s), jitter=0.15, rng=rng)
        else:  # PlantWild has no lesion marks: a "crop" is a random part there
            low = 0.45 if crop else 0.75
            cw, ch = (max(1, round(n * rng.uniform(low, 1))) for n in (w, h))
            x, y = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
            box = (int(x), int(y), int(x + cw), int(y + ch))
        return self.tf(img.crop(box)), self.y[i]


class TestPhotos(Dataset):
    """All views of a photo: (views, 3, size, size)."""

    def __init__(self, samples: list[dict], boxes: dict, size: int, views=VIEWS) -> None:
        self.samples, self.boxes, self.views = samples, boxes, views
        self.tf = T.Compose(
            [
                T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> torch.Tensor:
        s = self.samples[i]
        img = open_photo(s["image"])
        crop = {
            "whole": lambda: img,
            "own": lambda: img.crop(self.boxes[s["name"]]),
            "true": lambda: img.crop(roi_box(read_mask(s))),
        }
        return torch.stack([self.tf(crop[v]()) for v in self.views])


# ------------------------------------------------------------------ training
def mix(
    x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator, share: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """x and one-hot y. In `share` of the calls each photo is blended with another one, or gets a
    piece of it."""
    if rng.random() >= share:
        return x, y
    other = torch.as_tensor(rng.permutation(len(x)), device=x.device)
    if rng.random() < 0.5:
        lam = float(rng.beta(0.4, 0.4))
        return lam * x + (1 - lam) * x[other], lam * y + (1 - lam) * y[other]
    h, w = x.shape[-2:]
    side = math.sqrt(1 - rng.beta(1.0, 1.0))
    ch, cw = round(h * side), round(w * side)
    top, left = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    x = x.clone()
    x[..., top : top + ch, left : left + cw] = x[other][..., top : top + ch, left : left + cw]
    lam = 1 - ch * cw / (h * w)
    return x, lam * y + (1 - lam) * y[other]


def optimizer(model, cfg: DiseaseConfig) -> torch.optim.Optimizer:
    if cfg.layer_decay >= 1 or not hasattr(model, "group_matcher"):
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    from timm.optim import param_groups_layer_decay

    groups = param_groups_layer_decay(
        model,
        cfg.weight_decay,
        no_weight_decay_list=model.no_weight_decay(),
        layer_decay=cfg.layer_decay,
    )
    return torch.optim.AdamW(
        [
            {"params": g["params"], "weight_decay": g["weight_decay"], "lr": cfg.lr * g["lr_scale"]}
            for g in groups
        ]
    )


@torch.no_grad()
def predict(
    model, samples: list[dict], boxes: dict, cfg: DiseaseConfig, views=VIEWS, mirror: bool = True
) -> dict[str, np.ndarray]:
    """view -> scores before softmax; mirror adds "<view>_mirror" for the mirrored photo."""
    device = next(model.parameters()).device.type
    model.eval()
    out: dict[str, list] = {}
    dl = DataLoader(
        TestPhotos(samples, boxes, cfg.img_size, views),
        batch_size=max(1, cfg.batch_size),
        num_workers=cfg.workers,
    )
    for x in dl:
        n = len(x)
        for flip in (False, True)[: 1 + mirror]:
            z = x.flatten(0, 1).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                z = model(z.flip(-1) if flip else z)
            for k, v in enumerate(views):
                out.setdefault(v + "_mirror" * flip, []).append(
                    z.float().reshape(n, len(views), -1)[:, k].cpu().numpy()
                )
    return {k: np.concatenate(v) for k, v in out.items()}


def train(cfg: DiseaseConfig, make=build_classifier) -> bool:
    """Train at most cfg.part_epochs more epochs. True when all epochs are done (final.pt is
    written)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.pt").exists():
        return True
    tr, va, _, names = task(json.loads(Path(cfg.data).read_text()), cfg.job)
    last = out / "last.pt"
    model = make(len(names), cfg.net, pretrained=not last.exists(), drop_path=cfg.drop_path).to(
        device
    )
    opt = optimizer(model, cfg)
    ds = TrainPhotos(tr, names, cfg.img_size, cfg.crop_share)
    count = Counter(ds.y)
    w = torch.tensor([count[c] ** -cfg.balance_power for c in ds.y], dtype=torch.double)
    draws = cfg.draws or len(tr)
    micro = (
        draws // (cfg.batch_size * cfg.accumulate) * cfg.accumulate
    )  # batches per epoch, whole steps only
    assert micro, "fewer photos per epoch than one step needs"
    steps = cfg.epochs * micro // cfg.accumulate
    warm = max(1, steps // cfg.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ema = WeightAverage(model, cfg.ema) if cfg.ema else None
    start, history = 0, []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        for o, k in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            o.load_state_dict(ck[k])
        if ema:
            ema.avg, ema.steps = {k: v.to(device) for k, v in ck["ema"].items()}, ck["ema_steps"]
        start, history = ck["epoch"], ck["history"]
    else:
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        (out / "classes.json").write_text(json.dumps(names, indent=1))
        print(
            f"{cfg.name}: {len(names)} diseases, training photos {len(tr)} "
            f"{dict(Counter(s['source'] for s in tr))}, "
            f"validation {len(va)}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M "
            "values",
            flush=True,
        )
    end = min(cfg.epochs, start + (cfg.part_epochs or cfg.epochs))
    for epoch in range(start, end):
        seed_all(
            cfg.seed * 1000 + epoch
        )  # a continued run draws the same photos as an unbroken one
        rng = np.random.default_rng(cfg.seed * 1000 + epoch)
        dl = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            sampler=WeightedRandomSampler(w, micro * cfg.batch_size),
            num_workers=cfg.workers,
            pin_memory=device == "cuda",
            drop_last=True,
        )
        model.train()
        t0, total, skipped = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl):
            x = x.to(device, non_blocking=True)
            y = F.one_hot(y.to(device), len(names)).float()
            y = y * (1 - cfg.label_smoothing) + cfg.label_smoothing / len(names)
            x, y = mix(x, y, rng, cfg.mix_share)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                z = model(x)
            loss = F.cross_entropy(z.float(), y)
            scaler.scale(loss / cfg.accumulate).backward()
            total += loss.item()
            if (i + 1) % cfg.accumulate == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() < before:
                    skipped += 1
                else:
                    sched.step()
                    if ema:
                        ema.update(model)
        assert (
            skipped < micro // cfg.accumulate
        ), "every step of this epoch was skipped: the model is not learning"
        seconds = time.time() - t0
        if ema:
            ema.swap(model)
        z = predict(model, va, {}, cfg, views=("whole",), mirror=False)["whole"]
        yv = np.array([names.index(s["disease"]) for s in va])
        history.append(
            {
                "epoch": epoch + 1,
                "loss": total / micro,
                "seconds": seconds,
                "val_top1": topk_accuracy(z, yv, 1),
                "skipped": skipped,
            }
        )
        print(
            f"{cfg.name} epoch {epoch + 1}/{cfg.epochs}: loss {total / micro:.3f}, whole "
            f"validation photos {100 * history[-1]['val_top1']:.1f}%, "
            f"{seconds:.0f} s for {micro * cfg.batch_size} photos, skipped {skipped}, memory "
            f"{ram_gb()} GB"
            + (
                f", GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                if device == "cuda"
                else ""
            ),
            flush=True,
        )
        if epoch + 1 == cfg.epochs:  # the averaged weights are in the model now
            torch.save(
                {
                    k: v.half() if v.is_floating_point() else v
                    for k, v in model.state_dict().items()
                },
                out / "final.pt",
            )
        if ema:
            ema.swap(model)
        (out / "history.json").write_text(json.dumps(history, indent=1))
    if end < cfg.epochs:
        tmp = out / "last.tmp"
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": end,
                "history": history,
                "ema": ema.avg if ema else {},
                "ema_steps": ema.steps if ema else 0,
            },
            tmp,
        )
        os.replace(tmp, last)
        return False
    last.unlink(missing_ok=True)  # 1.5 GB that nobody needs any more
    return True


# ------------------------------------------------------------------ scoring
def top(p: np.ndarray, y: np.ndarray, classes: int) -> dict:
    return {
        "photos": len(y),
        "top1": topk_accuracy(p, y, 1),
        "top3": topk_accuracy(p, y, 3),
        "top5": topk_accuracy(p, y, 5),
        "macro_f1": float(macro_f1(p.argmax(1), y, classes)),
    }


def view_scores(
    z: dict[str, np.ndarray], y: np.ndarray, classes: int, mask: np.ndarray | None = None
) -> dict:
    """Scores of every view, of both = whole + own, and of each with the mirrored photo averaged
    in."""
    p = {k: softmax(v) for k, v in z.items()}
    p["both"] = (p["whole"] + p["own"]) / 2
    if "whole_mirror" in p:
        p["both_mirror"] = (p["whole_mirror"] + p["own_mirror"]) / 2
        for v in (*VIEWS, "both"):
            p[v + "_mirror"] = (p[v] + p[v + "_mirror"]) / 2
    m = np.ones(len(y), bool) if mask is None else mask
    return {k: top(v[m], y[m], classes) for k, v in p.items()}


def finish(cfg: DiseaseConfig, make=build_classifier) -> dict:
    """Score the finished model and write <name>.json."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    _, va, te, names = task(json.loads(Path(cfg.data).read_text()), cfg.job)
    boxes = {}
    for f in out.glob("boxes_*" + ("_dev" if cfg.dev else "") + ".json"):
        r = json.loads(f.read_text())
        if r["config"]["dev"] == cfg.dev:
            boxes |= r["boxes"]
    photos = [s for s in (va if cfg.dev else te) if s["name"] in boxes]
    if not cfg.dev:
        assert len(photos) == len(
            te
        ), f"{len(te) - len(photos)} test photos have no box: the boxes job is not complete"
    if cfg.job == "old":
        known = json.loads((Path(cfg.weights).parent / "classes.json").read_text())
        assert known == names, "notebook 03 has other diseases, or another order"
    model = make(len(names), cfg.net, pretrained=False)
    model.load_state_dict(
        torch.load(
            cfg.weights if cfg.job == "old" else out / cfg.name / "final.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    y = np.array([names.index(s["disease"]) for s in photos])
    z = predict(model.float().to(device), photos, boxes, cfg)
    np.savez_compressed(
        out / f"{cfg.name}_scores.npz",
        y=y,
        names=np.array([s["name"] for s in photos]),
        **{k: v.astype(np.float16) for k, v in z.items()},
    )
    res = {
        "config": asdict(cfg),
        "classes": len(names),
        "views": view_scores(z, y, len(names)),
        "values": sum(p.numel() for p in model.parameters()),
    }
    clean = np.array([not s["copied"] for s in photos])
    seen = np.array([not s["held"] for s in photos])
    if clean.any():
        res["no_copies"] = view_scores(z, y, len(names), clean)
    if seen.any() and not seen.all():
        res["our_112"] = view_scores(z, y, len(names), seen)
    pred = z["whole"].argmax(1)
    res["by_disease"] = {
        n: [int((y == c).sum()), float((pred[y == c] == c).mean())]
        for c, n in enumerate(names)
        if (y == c).any()
    }
    (out / f"{cfg.name}.json").write_text(json.dumps(res))
    print(
        cfg.name,
        "| whole photo",
        {k: round(100 * v, 2) for k, v in res["views"]["whole"].items() if k != "photos"},
        flush=True,
    )
    return res


# ------------------------------------------------------------------ Dice inside boxes
def tight_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def spot_boxes(
    mask: np.ndarray, most: int = 12, min_share: float = 0.0005
) -> list[tuple[int, int, int, int]]:
    """Boxes of the separate lesions, largest first. Specks below 0.05% of the photo get none."""
    boxes = lesion_boxes(mask, max(1, math.ceil(min_share * mask.size)))
    return sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:most]


def mark_in(boxes, img: Image.Image, mark, margin: float = 0.1) -> np.ndarray:
    """Run mark(photo part) -> mask on each box plus a margin, and keep only what lies inside the
    box itself."""
    w, h = img.size
    out = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in boxes:
        mx, my = round(margin * (x1 - x0)), round(margin * (y1 - y0))
        a, b, c, d = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
        part = mark(img.crop((a, b, c, d)))
        out[y0:y1, x0:x1] |= part[y0 - b : y1 - b, x0 - a : x1 - a]
    return out


def fill(boxes, shape) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = 1
    return out


def box_masks(img: Image.Image, true: np.ndarray, mark) -> dict[str, np.ndarray]:
    """The marked area found in different ways. The names starting with "true" get help from the answer:
    photo       whole photo, no help: the Dice in all our documents
    own_box     first the whole photo, then again inside the box around what was found: no help either
    true_box    inside one box around all true lesions
    true_boxes  inside a box around each true lesion
    fill_box, fill_boxes   no model at all: the true boxes painted full. Shows how much of the Dice the box gives away
    """
    found = mark(img)
    own, one, many = tight_box(found), tight_box(true), spot_boxes(true)
    return {
        "photo": found,
        "own_box": mark_in([own], img, mark) if own else found,
        "true_box": mark_in([one] if one else [], img, mark),
        "true_boxes": mark_in(many, img, mark),
        "fill_box": fill([one] if one else [], true.shape),
        "fill_boxes": fill(many, true.shape),
    }


def box_dice(cfg: DiseaseConfig, mark=None) -> dict:
    """The boxes job: own crops for the classifiers, and Dice for all ways of box_masks()."""
    samples = json.loads(Path(cfg.data).read_text())
    photos = [
        s
        for s in samples
        if s["split"] == ("val" if cfg.dev else "test") or (s["held"] and not cfg.dev)
    ]
    if cfg.dev:
        photos = photos[:: max(1, len(photos) // 60)]
    photos = photos[cfg.shard :: cfg.shards]
    if mark is None:
        from .train_lesion_v2 import V2Config, load_model

        device, le = "cuda" if torch.cuda.is_available() else "cpu", cfg.lesion
        model = (
            load_model(
                V2Config(
                    "", "", repo_dir=le["repo_dir"], size=le["size"], checkpoint=le["checkpoint"]
                ),
                le["weights"],
            )
            .to(device)
            .eval()
        )
        mark = lambda im: predict_mask(model, im, le["img_size"], device)
    t0, rows, boxes = time.time(), [], {}
    for i, s in enumerate(photos):
        img, true = open_photo(s["image"]), read_mask(s)
        masks = box_masks(img, true, mark)
        boxes[s["name"]] = roi_box(masks["photo"])
        for way, m in masks.items():
            rows.append(
                {
                    "way": way,
                    "image": s["name"],
                    "held": s["held"],
                    "copied": s["copied"],
                    "dice": dice(m, true),
                    "true_share": 100 * float(true.mean()),
                    "pred_share": 100 * float(m.mean()),
                }
            )
        if (i + 1) % 100 == 0:
            print(
                f"{cfg.name}: {i + 1}/{len(photos)} photos, {(time.time() - t0) / (i + 1):.2f} s "
                "each",
                flush=True,
            )
    res = {
        "config": asdict(cfg),
        "boxes": boxes,
        "rows": rows,
        "seconds_per_photo": (time.time() - t0) / max(1, len(photos)),
    }
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / f"{cfg.name}.json").write_text(json.dumps(res))
    print(f"{cfg.name}: {len(photos)} photos, {res['seconds_per_photo']:.2f} s each", flush=True)
    return res


def dice_table(out_dir: str | Path, dev: bool = False) -> dict:
    """group -> way -> dice_report. Groups: our 112 diseases, the same without copies, the
    held-out diseases."""
    rows = [
        r
        for f in sorted(Path(out_dir).glob("boxes_*.json"))
        for j in [json.loads(f.read_text())]
        if j["config"]["dev"] == dev
        for r in j["rows"]
    ]
    groups = {
        "test": lambda r: not r["held"],
        "test_no_copies": lambda r: not r["held"] and not r["copied"],
        "held_out": lambda r: r["held"],
    }
    ways = list(dict.fromkeys(r["way"] for r in rows))
    return {
        g: {w: dice_report([r for r in rows if r["way"] == w and ok(r)]) for w in ways}
        for g, ok in groups.items()
    }


def print_results(out_dir: str | Path, dev: bool = False) -> dict:
    res = {"dice": dice_table(out_dir, dev), "diseases": {}}
    print(
        f"paper: PlantHealthNet, 115 diseases, whole photo: top-1 {PAPER['top1']}, top-5 "
        f"{PAPER['top5']}; Dice {PAPER['dice']}\n"
    )
    for job in ("old", "control", "fair", "main"):
        f = Path(out_dir) / (job + ("_dev" if dev else "") + ".json")
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        res["diseases"][job] = {k: v for k, v in r.items() if k != "config"}
        print(f"{job}: {r['classes']} diseases, {r['values'] / 1e6:.1f} M values")
        for part in ("views", "our_112", "no_copies"):
            for v, s in r.get(part, {}).items():
                print(
                    f"  {part:9s} {v:13s} photos {s['photos']:5d} | top-1 {100 * s['top1']:.2f} | "
                    f"top-3 {100 * s['top3']:.2f} | "
                    f"top-5 {100 * s['top5']:.2f} | macro F1 {100 * s['macro_f1']:.2f}"
                )
    print("\nDice in percent: mean over the photos | all pixels together")
    for g, ways in res["dice"].items():
        for w, s in ways.items():
            if s["images"]:
                print(
                    f"  {g:15s} {w:11s} photos {s['images']:5d} | {100 * s['mean_dice']:.2f} | "
                    f"{100 * s['pooled_dice']:.2f}"
                )
    return res


# ------------------------------------------------------------------ one job
def run(cfg: DiseaseConfig) -> None:
    """All of a job. Training goes through several processes, so memory is given back in between."""
    if cfg.job == "boxes":
        box_dice(cfg)
        return
    if cfg.job != "old":
        final, hist = (Path(cfg.out_dir) / cfg.name / n for n in ("final.pt", "history.json"))
        done = lambda: len(json.loads(hist.read_text())) if hist.exists() else 0
        while not final.exists():
            before = done()
            rc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "agricl.training.train_diseases",
                    json.dumps(asdict(cfg)),
                    "part",
                ]
            ).returncode
            if not final.exists() and done() <= before:
                raise RuntimeError(f"{cfg.name} stopped in epoch {before + 1} (exit code {rc})")
            if rc:
                raise RuntimeError(f"{cfg.name}: a training part failed (exit code {rc})")
    finish(cfg)


if __name__ == "__main__":
    config = DiseaseConfig(**json.loads(sys.argv[1]))
    train(config) if sys.argv[2:] == ["part"] else run(config)
