"""Teach the small app models again, from the stronger teachers (notebook 15).

The app runs two small networks: LinkNet-ResNet18 marks the diseased area, MobileNetV3-Large names the disease. The
live ones (notebook 06) learned from the models of notebooks 01 and 04. The new ones learn from
  lesions    the lesion model of notebook 10
  diseases   the Swin-B of notebook 14 (job "main": our 112 diseases, never the three held-out ones)

What is different from notebook 06 (edge_train.py):
  - diseased PlantWild photos join in. They have no lesion marks, so there the teacher's marks are the target
  - healthy photos with an empty mask, so that less is marked on healthy plants
  - the teacher sees the same crop, colours and mixture as the student, and most of the loss is the teacher's answer
  - the weights are a running average, always the ones after the last epoch
  - each network is trained for two input sizes at once, on the same photos. The size is chosen on validation photos

Jobs, each in its own process:
  marks      the lesion teacher's answer for every training photo, saved once
  lesion     LinkNet-ResNet18 for all cfg.sizes
  disease    MobileNetV3-Large for all cfg.sizes
Scoring is in small_eval.py. It runs the exported ONNX files, exactly what the app would run.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import ColorJitter

from ..diagnosis.calibration import topk_accuracy
from ..data.lesion_dataset import MEAN, STD
from ..data.plantseg import open_photo
from ..evaluation.metrics import dice
from ..models.classifier import MOBILENET_V3, build_classifier
from ..models.linknet import LinkNet18
from ..models.sam2unet import structure_loss
from .train_diseases import SWIN_B, TrainPhotos, mix, predict, read_mask, task
from .train_lesion import _as_tuple, predict_mask
from .common import seed_all
from .train_lesion_v2 import FlipAverage, WeightAverage, dice_loss, ram_gb, zoom_box

SHARES = {
    "plantseg": 0.55,
    "plantwild": 0.30,
    "healthy": 0.15,
}  # of the photos drawn for the lesion student
LEAST_MARKED = 0.002  # PlantWild photos where the teacher marks less than this are left out: it found nothing there


@dataclass
class SmallConfig:
    data: str  # samples.json of train_diseases.prepare()
    healthy: str  # healthy.json: {"train": [paths], "val": [...], "test": [...]}
    out_dir: str
    soft_dir: str  # the teacher's marks
    job: str = "disease"  # marks, lesion or disease
    sizes: list = field(default_factory=lambda: [224, 320])  # input sizes of the students
    full: int = 384  # size of the training photos, and of the teacher's input
    batch_size: int = 64
    epochs: int = 50
    draws: int = 9000  # photos per epoch
    lr: float = 5e-4
    weight_decay: float = 0.01
    ema: float = 0.999
    temperature: float = 2.0
    own_share: float = 0.1  # disease: weight of the true label, the rest is the teacher's answer
    crop_share: float = 0.5
    mix_share: float = 0.5
    zoom_p: float = 0.5
    teacher: dict | None = (
        None  # disease: weights. marks: repo_dir, size, checkpoint, weights, img_size, threshold
    )
    workers: int = 2
    part_epochs: int = 5  # a new process after this many epochs, so memory cannot fill up
    check_every: int = (
        5  # validation photos are scored after every 5th epoch, only to watch the training
    )
    limit: int = 0  # >0: this many training photos, for the short test
    shard: int = 0
    shards: int = 1
    seed: int = 0

    @property
    def name(self) -> str:
        return self.job + (f"_{self.shard}" if self.job == "marks" else "")


LESION = dict(
    job="lesion", sizes=[352, 512], full=512, batch_size=16, epochs=50, draws=8000, lr=1e-3
)


# ------------------------------------------------------------------ photos
def photos(cfg: SmallConfig) -> tuple[list[dict], list[dict], list[str]]:
    """(training, validation, disease names): our 112 diseases, PlantSeg and PlantWild."""
    tr, va, _, names = task(json.loads(Path(cfg.data).read_text()), "main")
    if cfg.limit:
        rng = random.Random(cfg.seed)
        tr, va = rng.sample(tr, min(len(tr), cfg.limit)), rng.sample(va, min(len(va), 40))
    return tr, va, names


def soft_path(cfg: SmallConfig, s: dict) -> Path:
    return Path(cfg.soft_dir) / (Path(s["name"]).stem + ".png")


def marks(cfg: SmallConfig, teacher=None) -> dict:
    """Save the lesion teacher's probabilities (8-bit, its input size), and how much of each
    photo is diseased."""
    device, t = "cuda" if torch.cuda.is_available() else "cpu", cfg.teacher or {}
    if teacher is None:
        from .train_lesion_v2 import V2Config, load_model

        teacher = FlipAverage(
            load_model(
                V2Config(
                    "", "", repo_dir=t["repo_dir"], size=t["size"], checkpoint=t["checkpoint"]
                ),
                t["weights"],
            ),
            t["threshold"],
        )
    teacher = teacher.to(device).eval()
    Path(cfg.soft_dir).mkdir(parents=True, exist_ok=True)
    todo = photos(cfg)[0][cfg.shard :: cfg.shards]
    shares, t0 = {}, time.time()
    for i, s in enumerate(todo):
        x = open_photo(s["image"]).resize((t["img_size"],) * 2, Image.BILINEAR)
        x = TF.normalize(TF.to_tensor(x), MEAN, STD)[None].to(device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            p = torch.sigmoid(_as_tuple(teacher(x))[0].float())[0, 0].cpu().numpy()
        Image.fromarray((p * 255).round().astype(np.uint8)).save(soft_path(cfg, s))
        shares[s["name"]] = float(read_mask(s).mean()) if s["mask"] else float((p > 0.5).mean())
        if (i + 1) % 500 == 0:
            print(
                f"{cfg.name}: {i + 1}/{len(todo)} photos, {(time.time() - t0) / (i + 1):.2f} s "
                "each",
                flush=True,
            )
    res = {
        "config": asdict(cfg),
        "shares": shares,
        "seconds_per_photo": (time.time() - t0) / max(1, len(todo)),
    }
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / f"{cfg.name}.json").write_text(json.dumps(res))
    print(f"{cfg.name}: {len(todo)} photos, {res['seconds_per_photo']:.2f} s each", flush=True)
    return res


class LesionPhotos(Dataset):
    """x, true mask, teacher's marks, and 1 if the true mask is known. Healthy photos: both masks
    are empty."""

    def __init__(self, samples: list[dict], cfg: SmallConfig) -> None:
        self.samples, self.cfg = samples, cfg
        self.jitter = ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2, hue=0.05)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s, n = self.samples[i], self.cfg.full
        img = open_photo(s["image"])
        healthy = s["source"] == "healthy"
        empty = Image.new("L", img.size, 0)
        soft = empty if healthy else Image.open(soft_path(self.cfg, s))
        true = Image.fromarray(read_mask(s) * 255) if s["mask"] else empty
        part = (0.0, 0.0, 1.0, 1.0)
        if random.random() < self.cfg.zoom_p:  # a part around a lesion, in shares of the photo
            m = np.asarray(true if s["mask"] else soft) > 127
            top, left, h, w = zoom_box(m, 0.4)
            part = (
                left / m.shape[1],
                top / m.shape[0],
                (left + w) / m.shape[1],
                (top + h) / m.shape[0],
            )

        def cut(im: Image.Image, how) -> Image.Image:
            w, h = im.size
            return im.resize(
                (n, n),
                how,
                box=(part[0] * w, part[1] * h, min(w, part[2] * w), min(h, part[3] * h)),
            )

        ims = [cut(img, Image.BILINEAR), cut(true, Image.NEAREST), cut(soft, Image.BILINEAR)]
        turn = [k for k in (Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM) if random.random() < 0.5]
        k = random.randint(0, 3)
        turn += [(Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270)[k - 1]] if k else []
        for how in turn:
            ims = [im.transpose(how) for im in ims]
        x = TF.normalize(TF.to_tensor(self.jitter(ims[0])), MEAN, STD)
        y = torch.from_numpy((np.asarray(ims[1]) > 127).astype(np.float32))[None]
        return x, y, TF.to_tensor(ims[2]), float(healthy or bool(s["mask"]))


def lesion_photos(cfg: SmallConfig) -> tuple[list[dict], list[float]]:
    """Training photos of the lesion student and how often each is drawn:
    SHARES per source, small lesions more often."""
    share = {}
    for f in Path(cfg.out_dir).glob("marks_*.json"):
        share |= json.loads(f.read_text())["shares"]
    tr = photos(cfg)[0]
    missing = [s["name"] for s in tr if s["name"] not in share]
    assert (
        not missing
    ), f"{len(missing)} photos have no teacher marks: the marks job is not complete"
    kept = [s for s in tr if s["mask"] or share[s["name"]] >= LEAST_MARKED]
    print(
        f"{cfg.name}: {len(tr) - len(kept)} PlantWild photos left out, the teacher marks nothing "
        "there",
        flush=True,
    )
    healthy = json.loads(Path(cfg.healthy).read_text())["train"]
    if cfg.limit:
        healthy = random.Random(cfg.seed).sample(healthy, min(len(healthy), cfg.limit // 4))
    w = [max(share[s["name"]], 0.01) ** -0.5 for s in kept] + [1.0] * len(healthy)
    kept += [{"name": Path(p).name, "image": p, "mask": "", "source": "healthy"} for p in healthy]
    total = {k: sum(a for a, s in zip(w, kept) if s["source"] == k) for k in SHARES}
    return kept, [a / total[s["source"]] * SHARES[s["source"]] for a, s in zip(w, kept)]


# ------------------------------------------------------------------ students and losses
class Students(torch.nn.Module):
    """The same network once per input size. All get the same photos, each at its own size."""

    def __init__(self, sizes: list[int], make, mode: str) -> None:
        super().__init__()
        self.sizes, self.mode = list(sizes), mode
        self.nets = torch.nn.ModuleList([make() for _ in sizes])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for s, net in zip(self.sizes, self.nets):
            out.append(
                net(
                    x
                    if x.shape[-1] == s
                    else F.interpolate(
                        x, size=(s, s), mode=self.mode, align_corners=False, antialias=True
                    )
                )
            )
        return out


def disease_loss(outs, y: torch.Tensor, teacher: torch.Tensor, cfg: SmallConfig) -> torch.Tensor:
    """y: shares of the true diseases. teacher: its scores before softmax for the same photos."""
    t = cfg.temperature
    q = F.softmax(teacher.float() / t, 1)
    return sum(
        (1 - cfg.own_share)
        * F.kl_div(F.log_softmax(z.float() / t, 1), q, reduction="batchmean")
        * t
        * t
        + cfg.own_share * F.cross_entropy(z.float(), y)
        for z in outs
    )


def lesion_loss(outs, true: torch.Tensor, soft: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """The true marks where we have them, and the teacher's marks everywhere."""
    k, total = known > 0.5, 0.0
    for z in outs:
        z = z.float()
        if z.shape[-1] != true.shape[-1]:
            z = F.interpolate(z, size=true.shape[-2:], mode="bilinear", align_corners=False)
        total = total + F.binary_cross_entropy_with_logits(z, soft) + dice_loss(z, soft)
        if k.any():
            total = total + structure_loss(z[k], true[k]) + dice_loss(z[k], true[k])
    return total


@torch.no_grad()
def check(
    model: Students, va: list[dict], names: list[str], cfg: SmallConfig, device: str
) -> dict[str, float]:
    """Validation photos: top-1 on the crop around the true lesions, or mean Dice. Only to watch
    the training."""
    model.eval()
    out = {}
    for size, net in zip(model.sizes, model.nets):
        if cfg.job == "disease":
            z = predict(
                net,
                va,
                {},
                SimpleNamespace(img_size=size, batch_size=64, workers=cfg.workers),
                views=("true",),
                mirror=False,
            )["true"]
            out[str(size)] = topk_accuracy(z, np.array([names.index(s["disease"]) for s in va]), 1)
        else:
            out[str(size)] = float(
                np.mean(
                    [
                        dice(predict_mask(net, open_photo(s["image"]), size, device), read_mask(s))
                        for s in va
                    ]
                )
            )
    return out


# ------------------------------------------------------------------ training
def new_students(cfg: SmallConfig, classes: int, pretrained: bool) -> Students:
    if cfg.job == "disease":
        return Students(
            cfg.sizes,
            lambda: build_classifier(classes, MOBILENET_V3, pretrained=pretrained),
            "bicubic",
        )
    return Students(cfg.sizes, lambda: LinkNet18(pretrained=pretrained), "bilinear")


def disease_teacher(cfg: SmallConfig, names: list[str]) -> torch.nn.Module:
    w = Path(cfg.teacher["weights"])
    assert (
        json.loads((w.parent / "classes.json").read_text()) == names
    ), "the teacher has other diseases, or another order"
    model = build_classifier(len(names), SWIN_B, pretrained=False)
    model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return model.float()


def train(
    cfg: SmallConfig, students: Students | None = None, teacher: torch.nn.Module | None = None
) -> bool:
    """Train at most cfg.part_epochs more epochs. True when all are done: <job>_<size>.pt and
    <job>.json are written."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{cfg.name}.json").exists():
        return True
    tr, va, names = photos(cfg)
    last, hist = out / f"{cfg.name}_last.pt", out / f"{cfg.name}_history.json"
    seed_all(cfg.seed)
    model = (students or new_students(cfg, len(names), pretrained=not last.exists())).to(device)
    if cfg.job == "disease":
        ds = TrainPhotos(tr, names, cfg.full, cfg.crop_share)
        count = np.bincount(ds.y, minlength=len(names))
        w = [count[c] ** -0.5 for c in ds.y]
        teacher = (teacher or disease_teacher(cfg, names)).to(device).eval().requires_grad_(False)
    else:
        kept, w = lesion_photos(cfg)
        ds = LesionPhotos(kept, cfg)
    batches = cfg.draws // cfg.batch_size
    assert batches, "fewer photos per epoch than one step needs"
    steps, warm = cfg.epochs * batches, max(1, batches // 2)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ema = WeightAverage(model, cfg.ema)
    start, history = 0, []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        for o, k in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            o.load_state_dict(ck[k])
        ema.avg, ema.steps = {k: v.to(device) for k, v in ck["ema"].items()}, ck["ema_steps"]
        start, history = ck["epoch"], ck["history"]
    else:
        print(
            f"{cfg.name}: {len(ds)} training photos, {len(va)} validation, sizes {cfg.sizes}, "
            f"{sum(p.numel() for p in model.nets[0].parameters()) / 1e6:.1f} M values each",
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
            num_workers=cfg.workers,
            pin_memory=device == "cuda",
            drop_last=True,
            sampler=WeightedRandomSampler(
                torch.tensor(w, dtype=torch.double), batches * cfg.batch_size
            ),
        )
        model.train()
        t0, total, skipped = time.time(), 0.0, 0
        for batch in dl:
            batch = [b.to(device, non_blocking=True) for b in batch]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                if cfg.job == "disease":
                    x, y = mix(
                        batch[0], F.one_hot(batch[1], len(names)).float(), rng, cfg.mix_share
                    )
                    with torch.no_grad():
                        t = teacher(x)
                else:
                    x = batch[0]
                outs = model(x)
            loss = (
                disease_loss(outs, y, t, cfg)
                if cfg.job == "disease"
                else lesion_loss(outs, *(b.float() for b in batch[1:]))
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            if scaler.get_scale() < before:
                skipped += 1
            else:
                sched.step()
                ema.update(model)
        assert skipped < batches, "every step of this epoch was skipped: the model is not learning"
        rec = {
            "epoch": epoch + 1,
            "loss": total / batches,
            "seconds": time.time() - t0,
            "skipped": skipped,
        }
        done = epoch + 1 == cfg.epochs
        if done or (epoch + 1) % cfg.check_every == 0:
            ema.swap(model)  # the averaged weights are scored and saved
            rec["val"] = check(model, va, names, cfg, device)
            if done:
                for size, net in zip(model.sizes, model.nets):
                    torch.save(
                        {k: v.cpu() for k, v in net.state_dict().items()},
                        out / f"{cfg.job}_{size}.pt",
                    )
            ema.swap(model)
        history.append(rec)
        hist.write_text(json.dumps(history))
        print(
            f"{cfg.name} epoch {epoch + 1}/{cfg.epochs}: loss {rec['loss']:.3f}, "
            f"{rec['seconds']:.0f} s for {batches * cfg.batch_size} photos, "
            f"skipped {skipped}, memory {ram_gb()} GB"
            + (
                f", GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                if device == "cuda"
                else ""
            )
            + (
                f", validation {({k: round(100 * v, 1) for k, v in rec['val'].items()})}"
                if "val" in rec
                else ""
            ),
            flush=True,
        )
    if end < cfg.epochs:
        tmp = out / f"{cfg.name}_last.tmp"
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": end,
                "history": history,
                "ema": ema.avg,
                "ema_steps": ema.steps,
            },
            tmp,
        )
        os.replace(tmp, last)
        return False
    if cfg.job == "disease":
        (out / "classes.json").write_text(json.dumps(names, indent=1))
    (out / f"{cfg.name}.json").write_text(json.dumps({"config": asdict(cfg), "history": history}))
    last.unlink(missing_ok=True)
    return True


def run(cfg: SmallConfig) -> None:
    """All of a job. Training goes through several processes, so memory is given back in between."""
    if cfg.job == "marks":
        marks(cfg)
        return
    final, hist = (Path(cfg.out_dir) / f"{cfg.name}{e}.json" for e in ("", "_history"))
    done = lambda: len(json.loads(hist.read_text())) if hist.exists() else 0
    while not final.exists():
        before = done()
        rc = subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "agricl.training.train_small",
                json.dumps(asdict(cfg)),
                "part",
            ]
        ).returncode
        if rc or (not final.exists() and done() <= before):
            raise RuntimeError(f"{cfg.name} stopped in epoch {before + 1} (exit code {rc})")


# ------------------------------------------------------------------ export
def export(
    out_dir: str | Path,
    sizes: dict[str, list[int]],
    data: str,
    onnx_dir: str | Path,
    calibration: int = 100,
) -> dict[str, dict]:
    """Every student as ONNX, the lesion students also as INT8 (INT8 cost MobileNetV3 12.7 points in notebook 06).
    Returns {"lesion": {name: [file, size]}, "disease": {...}} for small_eval."""
    from ..diagnosis.edge import to_input
    from ..evaluation.edge_eval import quantize_int8
    from .edge_train import export_onnx

    out, onnx_dir = Path(out_dir), Path(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    names = json.loads((out / "classes.json").read_text())
    tr = task(json.loads(Path(data).read_text()), "main")[0]
    some = random.Random(0).sample(tr, min(len(tr), calibration))
    found: dict[str, dict] = {"lesion": {}, "disease": {}}
    for job, job_sizes in sizes.items():
        for size in job_sizes:
            net = (
                build_classifier(len(names), MOBILENET_V3, pretrained=False)
                if job == "disease"
                else LinkNet18(pretrained=False)
            )
            net.load_state_dict(
                torch.load(out / f"{job}_{size}.pt", map_location="cpu", weights_only=True)
            )
            file = onnx_dir / f"{job}_{size}_fp32.onnx"
            export_onnx(net, file, size)
            found[job][f"{size}_fp32"] = [str(file), size]
            if job == "lesion":
                int8 = onnx_dir / f"{job}_{size}_int8.onnx"
                quantize_int8(file, int8, [to_input(open_photo(s["image"]), size) for s in some])
                found[job][f"{size}_int8"] = [str(int8), size]
    return found


if __name__ == "__main__":
    config = SmallConfig(**json.loads(sys.argv[1]))
    train(config) if sys.argv[2:] == ["part"] else run(config)
