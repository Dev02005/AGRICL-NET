"""Our disease models against base paper 3 (PlantKD-CLNet) on a 10-class tomato test (notebook 13).

From the paper (Shruthi et al., Ingenierie des Systemes d'Information 31, 2026, 243-251): "Tomato_10", ten classes,
10,001 + 912 + 33 photos, 224 px; 5-fold cross-validation, each fold 80% training, 10% validation, 10% test, the mean
counts. MobileNetV2 teacher 95.8%, final small model 97.0% and 3.7 MB, also after learning the classes in four phases.

The paper does not say where its photos come from. We use the public set that fits best: kaustubhb999/tomatoleaf,
ten classes, 11,000 PlantVillage photos. So this is a similar test, not the identical one.

PlantVillage has several photos of each leaf, and this set also has altered copies. Two ways of making the folds:
  random   photos are dealt out one by one, as usual (the paper mentions no grouping): compare this with 97.0
  leaf     all photos and copies of one leaf stay on one side (leaf_group in rajandasguptaml/
           tomato-leaf-shared-leaves-and-augmented-copies): the stricter, more honest number

Settings were fixed before any test photo was scored: always the weights after the last epoch. The validation parts
are not used in the real run; dev=True (the short test) scores them instead of the test parts.

Models, all starting from ImageNet weights only:
  mobilenetv2   the paper's teacher network with plain training: shows how hard our test is
  swin          Swin-Tiny, our big disease model, the teacher of the next two
  large         MobileNetV3-Large, the design in our live app
  small         MobileNetV3-Small, smaller than the paper's 3.7 MB
  large_steps, small_steps   the same two learning the classes in four phases (4 + 2 + 2 + 2) with a memory of
                50 photos per class; no teacher that knows later classes is used
Scores are for the weights saved as 16-bit numbers, the size we report.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..diagnosis.calibration import macro_f1
from ..cl.core import forgetting, herding_select
from ..cl.model import IncrementalNet, kd_loss
from ..models.classifier import MOBILENET_V3, SWIN_T, build_classifier
from .common import seed_all
from .train_pdsnets import normalize

PAPER = {"accuracy": 97.0, "teacher_accuracy": 95.8, "size_mb": 3.7}
NETS = {
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
    "swin": SWIN_T,
    "large": MOBILENET_V3,
    "small": "mobilenetv3_small_100.lamb_in1k",
}
MODELS = ("mobilenetv2", "swin", "large", "small", "large_steps", "small_steps")
PHASES = (4, 2, 2, 2)


@dataclass
class TomatoConfig:
    data: str  # .npz written by prepare()
    out_dir: str
    split: str = "leaf"  # random or leaf
    fold: int = 0
    models: tuple = field(default_factory=lambda: MODELS)
    epochs: int = 30
    swin_epochs: int = 12
    step_epochs: int = 15  # each later phase of the *_steps models
    batch_size: int = 64
    lr: float = 5e-4
    swin_lr: float = 1e-4
    weight_decay: float = 0.05
    kd_alpha: float = 0.7
    kd_temperature: float = 4.0
    memory_per_class: int = 50
    dev: bool = False

    @property
    def name(self) -> str:
        return f"{self.split}_{self.fold}" + ("_dev" if self.dev else "")


# ------------------------------------------------------------------ photos and folds
def read_list(csv_path: str | Path, photo_root: str | Path) -> list[dict]:
    """Rows with file, cls and group. Checks that the leaf groups hold what they promise."""
    root = Path(photo_root)
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = [
            {
                "file": root / r["path"],
                "cls": r["cls"],
                "group": r["leaf_group"],
                "same": [
                    (r["cls"], k, r[k]) for k in ("pv_leaf_id", "source_file", "md5_pixels") if r[k]
                ],
            }
            for r in csv.DictReader(f)
        ]
    groups = defaultdict(set)
    for r in rows:
        assert r["group"], f"no leaf group: {r['file']}"
        for key in r.pop("same"):
            groups[key].add(r["group"])
    split = [k for k, g in groups.items() if len(g) > 1]
    assert (
        not split
    ), f"{len(split)} leaves or copies are in more than one group, for example {split[:3]}"
    missing = [r["file"] for r in rows if not r["file"].is_file()]
    assert not missing, f"{len(missing)} listed photos are missing, for example {missing[:2]}"
    return rows


def prepare(rows: list[dict], out: str | Path, size: int = 224, workers: int = 8) -> dict:
    """All photos in one .npz: photos (N, 3, size, size) uint8, labels, leaf groups, class names."""
    load = lambda r: np.asarray(
        Image.open(r["file"]).convert("RGB").resize((size, size), Image.BICUBIC)
    ).transpose(2, 0, 1)
    with ThreadPoolExecutor(workers) as ex:
        x = np.stack(list(ex.map(load, rows)))
    classes = sorted({r["cls"] for r in rows})
    ids = {g: i for i, g in enumerate(sorted({r["group"] for r in rows}))}
    np.savez(
        out,
        x=x,
        y=np.array([classes.index(r["cls"]) for r in rows]),
        group=np.array([ids[r["group"]] for r in rows]),
        classes=np.array(classes),
    )
    return {
        "photos": len(rows),
        "classes": dict(Counter(r["cls"] for r in rows)),
        "leaf_groups": len(ids),
    }


def ten_parts(y: np.ndarray, group: np.ndarray, seed: int = 0) -> np.ndarray:
    """Part 0 to 9 of every photo. Groups stay together; each part gets about 10% of every class."""
    members = defaultdict(list)
    for i, g in enumerate(group):
        members[g].append(i)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))  # large groups first, so the parts end up even
    counts, part = np.zeros((10, int(y.max()) + 1)), np.empty(len(y), int)
    for g in order:
        c = Counter(y[members[g]].tolist()).most_common(1)[0][0]
        p = min(range(10), key=lambda k: (counts[k, c], counts[k].sum(), k))
        part[members[g]] = p
        for i in members[g]:
            counts[p, y[i]] += 1
    return part


def fold_indices(y: np.ndarray, group: np.ndarray, split: str, fold: int) -> tuple[np.ndarray, ...]:
    """Training 80%, validation 10%, test 10% of one of the 5 folds."""
    part = ten_parts(y, {"leaf": group, "random": np.arange(len(y))}[split])
    val, test = part == 2 * fold, part == 2 * fold + 1
    return np.flatnonzero(~val & ~test), np.flatnonzero(val), np.flatnonzero(test)


# ------------------------------------------------------------------ training
def augment(x: torch.Tensor) -> torch.Tensor:
    """x in 0..1: flips, turns up to 30 degrees, zoom 0.8 to 1.3, brightness, contrast and
    colour."""
    n, d = len(x), x.device
    r = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(n, *s, device=d)
    a, z = r(-30, 30) * math.pi / 180, 1 / r(0.8, 1.3)
    fx, fy = (torch.randint(0, 2, (2, n), device=d) * 2 - 1).float()
    row = lambda *v: torch.stack(v, 1)
    theta = torch.stack(
        [
            row(z * a.cos() * fx, -z * a.sin(), r(-0.1, 0.1)),
            row(z * a.sin() * fx * fy, z * a.cos() * fy, r(-0.1, 0.1)),
        ],
        1,
    )
    x = F.grid_sample(
        x,
        F.affine_grid(theta, x.shape, align_corners=False),
        padding_mode="reflection",
        align_corners=False,
    )
    x = x * r(0.75, 1.25, 1, 1, 1) * r(0.92, 1.08, 3, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    return ((x - mean) * r(0.75, 1.25, 1, 1, 1) + mean).clamp(0, 1)


def fit(
    model, x, y, epochs: int, lr: float, cfg: TomatoConfig, teacher=None, old=None, tag: str = ""
) -> None:
    """Train on the photos x (uint8, on the device) with labels y; the weights after the last epoch stay.
    teacher: a big model for the same classes. old: the model before new classes were added."""
    device = x.device.type
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    per_epoch = max(1, len(x) // cfg.batch_size)
    steps = epochs * per_epoch
    warm = max(1, min(per_epoch, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    weight = (1 / torch.bincount(y).clamp(min=1).float().sqrt())[
        y
    ]  # classes with few photos are drawn more often
    share = old.n_classes / model.n_classes if old is not None else 0.0
    t0 = time.time()
    for epoch in range(epochs):
        order, total = torch.multinomial(weight, len(x), replacement=old is not None), 0.0
        for i in range(per_epoch):
            idx = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            bx, by = normalize(augment(x[idx].float() / 255)), y[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out = model(bx).float()
                with torch.no_grad():
                    guide = (teacher or old)(bx).float() if teacher or old else None
            loss = F.cross_entropy(out, by, label_smoothing=0.1)
            if teacher is not None:
                loss = (1 - cfg.kd_alpha) * loss + cfg.kd_alpha * kd_loss(
                    out, guide, cfg.kd_temperature
                )
            elif old is not None:
                loss = (1 - share) * loss + share * kd_loss(out, guide, 2.0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
    print(
        f"{cfg.name} {tag}: {epochs} epochs on {len(x)} photos, last loss {total / per_epoch:.3f}, "
        f"{(time.time() - t0) / epochs:.1f} s per epoch",
        flush=True,
    )


@torch.no_grad()
def predict(model, x: torch.Tensor, features: bool = False, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        bx = normalize(x[i : i + batch].float() / 255)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            out.append((model.features(bx) if features else model(bx)).float().cpu())
    return torch.cat(out).numpy()


def to_16bit(model) -> float:
    """Round the weights to 16-bit numbers in place. Returns their size in MB."""
    size = 0
    for v in model.state_dict().values():
        if v.is_floating_point():
            v.copy_(v.half().float())
            size += 2 * v.numel()
        else:
            size += v.numel() * v.element_size()
    return size / 1e6


def score(model, x: torch.Tensor, y: np.ndarray, classes: int) -> dict:
    pred = predict(model, x).argmax(1)
    cm = np.bincount(classes * y + pred, minlength=classes**2).reshape(classes, classes)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(macro_f1(pred, y, classes)),
        "confusion": cm.tolist(),
    }


def learn_in_steps(
    net: str, x, y, tx, ty: np.ndarray, cfg: TomatoConfig, make=IncrementalNet
) -> dict:
    """The classes arrive in four phases. After a phase only cfg.memory_per_class photos of each
    class are kept."""
    order = np.random.default_rng(cfg.fold).permutation(
        sum(PHASES)
    )  # which classes come first differs per fold
    new_id = torch.as_tensor(np.argsort(order), device=x.device)
    y, ty = new_id[y], new_id.cpu().numpy()[ty]
    ends = np.cumsum(PHASES)
    model = make(PHASES[0], NETS[net]).to(x.device)
    memory: list[int] = []
    acc, after = np.full((len(PHASES), len(PHASES)), np.nan), []
    for t, end in enumerate(ends):
        start = end - PHASES[t]
        idx = torch.nonzero((y >= start) & (y < end))[:, 0].tolist() + memory
        old = None
        if t:
            old = copy.deepcopy(model).eval().requires_grad_(False)
            model.expand(PHASES[t])
        fit(
            model,
            x[idx],
            y[idx],
            cfg.step_epochs if t else cfg.epochs,
            cfg.lr / 2 if t else cfg.lr,
            cfg,
            old=old,
            tag=f"{net}_steps phase {t}",
        )
        if t:
            model.weight_align(int(start))
        for c in range(start, end):
            mine = torch.nonzero(y == c)[:, 0].tolist()
            memory += [
                mine[i]
                for i in herding_select(
                    predict(model, x[mine], features=True), cfg.memory_per_class
                )
            ]
        if t == len(PHASES) - 1:
            size = to_16bit(model)
        m = ty < end
        pred = predict(model, tx[np.flatnonzero(m)]).argmax(1)
        after.append(float((pred == ty[m]).mean()))
        for j in range(t + 1):
            k = (ty[m] >= ends[j] - PHASES[j]) & (ty[m] < ends[j])
            acc[t, j] = (pred[k] == ty[m][k]).mean()
    res = score(model, tx, ty, len(order))
    back = np.argsort(order)  # confusion table in the usual class order
    res["confusion"] = np.array(res["confusion"])[back][:, back].tolist()
    return res | {
        "after_each_phase": after,
        "forgetting": forgetting(acc),
        "size_mb": size,
        "values": sum(p.numel() for p in model.parameters()),
    }


def run(cfg: TomatoConfig, build=build_classifier, make=IncrementalNet) -> dict:
    """All models on one fold. Writes <name>.json, and for fold 0 the small models' weights."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(cfg.data)
    y, group, classes = d["y"], d["group"], [str(c) for c in d["classes"]]
    train, val, test = fold_indices(y, group, cfg.split, cfg.fold)
    scored = val if cfg.dev else test
    if cfg.split == "leaf":
        assert not set(group[train]) & set(group[scored]), "a leaf is on both sides"
    photos = d["x"]
    x, tx = (torch.from_numpy(photos[i]).to(device) for i in (train, scored))
    ty, yy = y[scored], torch.from_numpy(y[train]).to(device)
    res = {
        "config": asdict(cfg),
        "classes": classes,
        "train_photos": len(train),
        "scored_photos": len(scored),
        "leaf_also_in_training": float(np.isin(group[scored], group[train]).mean()),
        "models": {},
    }
    teacher = None
    for name in cfg.models:
        seed_all(cfg.fold)
        t0 = time.time()
        if name.endswith("_steps"):
            r = learn_in_steps(name[:-6], x, yy, tx, ty, cfg, make)
        else:
            swin = name == "swin"
            model = build(len(classes), NETS[name]).to(device)
            guide = teacher if name in ("large", "small") else None
            assert guide is not None or name in (
                "swin",
                "mobilenetv2",
            ), "put swin before the models it teaches"
            fit(
                model,
                x,
                yy,
                cfg.swin_epochs if swin else cfg.epochs,
                cfg.swin_lr if swin else cfg.lr,
                cfg,
                guide,
                tag=name,
            )
            size = to_16bit(model)
            r = score(model, tx, ty, len(classes)) | {
                "size_mb": size,
                "values": sum(p.numel() for p in model.parameters()),
            }
            if swin:
                teacher = model.eval().requires_grad_(False)
            elif cfg.fold == 0 and guide is not None:
                torch.save(
                    {
                        k: v.half() if v.is_floating_point() else v
                        for k, v in model.state_dict().items()
                    },
                    out / f"{cfg.name}_{name}.pt",
                )
        r["minutes"] = (time.time() - t0) / 60
        res["models"][name] = r
        print(
            f"{cfg.name} {name}: accuracy {100 * r['accuracy']:.2f} | macro F1 "
            f"{100 * r['macro_f1']:.2f} | "
            f"{r['size_mb']:.2f} MB | {r['minutes']:.1f} min"
            + (f" | forgetting {r['forgetting']:.3f}" if "forgetting" in r else ""),
            flush=True,
        )
    tmp = out / f"{cfg.name}.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out / f"{cfg.name}.json")
    return res


# ------------------------------------------------------------------ report
def table(out_dir: str | Path, dev: bool = False) -> dict:
    """split -> model -> mean over the folds, lowest and highest fold. Accuracy and F1 in
    percent."""
    runs = defaultdict(lambda: defaultdict(list))
    shared = defaultdict(list)
    for f in sorted(Path(out_dir).glob("*.json")):
        r = json.loads(f.read_text())
        if "config" in r and r["config"]["dev"] == dev:
            shared[r["config"]["split"]].append(r["leaf_also_in_training"])
            for m, s in r["models"].items():
                runs[r["config"]["split"]][m].append(s | {"classes": r["classes"]})
    out = {}
    for split, models in runs.items():
        out[split] = {"leaf_also_in_training": float(np.mean(shared[split])), "models": {}}
        for m, rs in models.items():
            a = [100 * r["accuracy"] for r in rs]
            cm = np.sum([r["confusion"] for r in rs], axis=0)
            e = {
                "folds": len(rs),
                "accuracy": float(np.mean(a)),
                "min": min(a),
                "max": max(a),
                "macro_f1": float(100 * np.mean([r["macro_f1"] for r in rs])),
                "size_mb": rs[0]["size_mb"],
                "values": rs[0]["values"],
                "by_class": dict(zip(rs[0]["classes"], (100 * np.diag(cm) / cm.sum(1)).tolist())),
            }
            if "forgetting" in rs[0]:
                e["forgetting"] = float(np.mean([r["forgetting"] for r in rs]))
                e["after_each_phase"] = (
                    100 * np.mean([r["after_each_phase"] for r in rs], axis=0)
                ).tolist()
            out[split]["models"][m] = e
    return out


def print_table(res: dict) -> None:
    print(
        f"paper: PlantKD-CLNet {PAPER['accuracy']}% with {PAPER['size_mb']} MB, its MobileNetV2 "
        f"teacher {PAPER['teacher_accuracy']}%"
    )
    for split, s in res.items():
        print(
            f"\n{split} folds ({100 * s['leaf_also_in_training']:.0f}% of the scored photos show a "
            "leaf that is also in training)"
        )
        for m, e in s["models"].items():
            print(
                f"  {m:12s} accuracy {e['accuracy']:6.2f} ({e['min']:.2f} to {e['max']:.2f}, "
                f"{e['folds']} folds) | macro F1 "
                f"{e['macro_f1']:.2f} | {e['size_mb']:.2f} MB, {e['values'] / 1e6:.2f} M values"
                + (
                    f" | forgetting {e['forgetting']:.3f} | after each phase "
                    + ", ".join(f"{v:.1f}" for v in e["after_each_phase"])
                    if "forgetting" in e
                    else ""
                )
            )


if __name__ == "__main__":
    run(TomatoConfig(**json.loads(sys.argv[1])))
