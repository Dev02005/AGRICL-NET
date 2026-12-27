"""Photo lists for the plant and health check (notebook 09). NumPy and Pillow only.

Every photo becomes an Item(path, plant, healthy, source, split). Plants are the
34 PlantSeg plant names in lower case, or "other" for fruit and vegetables of
other plants.

Sources (layouts checked 2026-12-08):
  plantseg   diseased leaves and fruit, 34 plants. PlantSeg split; the 3 held-out
             diseases become split "unseen" (never trained on).
  plantwild  PlantWild v1 (huggingface.co/datasets/uqtwei2/PlantWild, plantwild.zip):
             healthy leaves of 30 plants in folders "images/<plant> leaf"; official
             split in trainval.txt, lines "<class>/<file>=<class id>=<mode>",
             mode 0 test, 1 train, 2 val. CC BY-NC-ND 4.0.
  fruits360  Fruits-360 (kaggle moltean/fruits): fruits-360_100x100/fruits-360/
             {Training,Test}/<Name N>/ on a white background. CC BY-SA 4.0.
  fresh      "Fresh and Stale Images of Fruits and Vegetables" (kaggle
             raghavrpotdar/...): fresh_<name>/ folders; stale ones are skipped. CC0.
  fruitnet   FruitNet (kaggle shashwatwork/fruitnet-indian-fruits-dataset-with-quality):
             "Good Quality_Fruits/<Fruit>_Good/"; bad and mixed ones are skipped. CC BY-SA 4.0.
  mpd        Multiple Plant Diseases (kaggle samareshkumar/multipleplantdiseases, checked
             2026-12-20): leaf folders "dataset/<Plant>___<Class>" ("Chili__healthy" has
             two underscores). Only MPD_PLANTS are used, healthy and diseased, so the
             source is not "always healthy". Its corn, capsicum, potato and tomato folders
             are PlantVillage copies and are skipped; bottle gourd, chili, onion and pea
             are not among the 34 plants. CC0. Gives wheat its only healthy photos.
Stale, bad-quality and rotten fruit is skipped rather than called "diseased":
rot after harvest is not one of the plant diseases the system names.
"""

from __future__ import annotations

import os
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..diagnosis.plant_check import OTHER, PLANTS
from .plantseg import load_records, split_seen_unseen

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# First word of a fruit or vegetable folder name -> PlantSeg plant.
FRUIT_WORDS = {
    "apple": "apple",
    "banana": "banana",
    "basil": "basil",
    "bean": "bean",
    "beans": "bean",
    "blueberry": "blueberry",
    "broccoli": "broccoli",
    "cabbage": "cabbage",
    "carrot": "carrot",
    "cauliflower": "cauliflower",
    "celery": "celery",
    "cherry": "cherry",
    "coffee": "coffee",
    "corn": "corn",
    "cucumber": "cucumber",
    "eggplant": "eggplant",
    "aubergine": "eggplant",
    "garlic": "garlic",
    "ginger": "ginger",
    "grape": "grape",
    "lettuce": "lettuce",
    "peach": "peach",
    "plum": "plum",
    "potato": "potato",
    "raspberry": "raspberry",
    "rice": "rice",
    "soybean": "soybean",
    "squash": "squash",
    "strawberry": "strawberry",
    "tobacco": "tobacco",
    "tomato": "tomato",
    "wheat": "wheat",
    "zucchini": "zucchini",
    "pepper": "bell pepper",
    "capsicum": "bell pepper",
    "lemon": "citrus",
    "lime": "citrus",
    "limes": "citrus",
    "orange": "citrus",
    "mandarine": "citrus",
    "mandarin": "citrus",
    "clementine": "citrus",
    "grapefruit": "citrus",
    "tangelo": "citrus",
    "pomelo": "citrus",
}
# Names whose first word would give the wrong plant; these folders are left out.
SKIP_NAMES = ("potato sweet", "sweet potato", "pepper chili", "chili pepper", "pepino", "kumquat")
SPLIT_SHARES = (0.8, 0.1)  # train, val; the rest is test (sources without their own split)
# Multiple Plant Diseases: plants used (folder plant name -> PlantSeg plant).
MPD_PLANTS = {
    "cabbage": "cabbage",
    "cauliflower": "cauliflower",
    "cucumber": "cucumber",
    "rice": "rice",
    "wheat": "wheat",
}
MPD_HEALTHY = {"healthy", "healthy leaf", "fresh leaf"}  # class names meaning a healthy leaf


@dataclass(frozen=True)
class Item:
    path: Path
    plant: str  # one of PLANTS, or OTHER
    healthy: bool
    source: str
    split: str  # "train" | "val" | "test" | "unseen"


def fruit_plant(folder: str) -> str | None:
    """Folder name ("Apple Red 1", "fresh_capsicum", "Lime_Good") -> plant, OTHER, or None to
    skip."""
    n = folder.lower().replace("_", " ").strip()
    n = re.sub(r"^fresh\s+", "", n)
    n = re.sub(r"\s+good$", "", n)
    n = re.sub(r"\s+\d+$", "", n).strip()
    if not n or any(n.startswith(s) for s in SKIP_NAMES):
        return None
    return FRUIT_WORDS.get(n.split()[0], OTHER)


def hash_split(key: str, shares: tuple[float, float] = SPLIT_SHARES) -> str:
    """Stable train/val/test split from a file name (same answer on every machine)."""
    u = zlib.crc32(key.encode("utf-8")) / 2**32
    return "train" if u < shares[0] else "val" if u < shares[0] + shares[1] else "test"


def images_in(folder: Path) -> list[Path]:
    # os.scandir knows file vs folder from the directory listing itself, so no extra disk call per
    # photo: much faster on Kaggle's network-mounted inputs (Fruits-360 alone has 369,000 files).
    with os.scandir(folder) as entries:
        return sorted(
            Path(e.path)
            for e in entries
            if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS
        )


# ------------------------------------------------------------------ sources
def plantseg_items(root: str | Path) -> list[Item]:
    seen, unseen = split_seen_unseen(load_records(root))
    return [Item(r.image, r.plant.lower(), False, "plantseg", r.split) for r in seen] + [
        Item(r.image, r.plant.lower(), False, "plantseg", "unseen") for r in unseen
    ]


def plantwild_items(root: str | Path) -> list[Item]:
    """Healthy leaves only: folders named "<plant> leaf" for a PlantSeg plant."""
    root = Path(root)
    modes = {"0": "test", "1": "train", "2": "val"}
    out = []
    for line in (root / "trainval.txt").read_text(encoding="utf-8").splitlines():
        parts = line.strip().rsplit("=", 2)
        if len(parts) != 3:
            continue
        rel, _, mode = parts
        folder = rel.split("/")[0]
        if folder.endswith(" leaf") and folder[:-5] in PLANTS and mode in modes:
            path = root / "images" / rel
            if path.exists():
                out.append(Item(path, folder[:-5], True, "plantwild", modes[mode]))
    return out


def fruits360_items(root: str | Path) -> list[Item]:
    """Training -> train/val by file-name hash; Test -> test. Uses the 100x100 copy if there are
    several."""
    root = Path(root)
    found = [
        p
        for pat in ("Training", "*/Training", "*/*/Training", "*/*/*/Training")
        for p in root.glob(pat)
    ]
    trees = sorted(
        {p.parent for p in found if p.is_dir() and (p.parent / "Test").is_dir()},
        key=lambda p: ("100x100" not in str(p), str(p)),
    )
    if not trees:
        return []
    out = []
    for split_dir in ("Training", "Test"):
        for folder in sorted(p for p in (trees[0] / split_dir).iterdir() if p.is_dir()):
            plant = fruit_plant(folder.name)
            if plant is None:
                continue
            for img in images_in(folder):
                split = (
                    "test"
                    if split_dir == "Test"
                    else (
                        "train"
                        if hash_split(f"{folder.name}/{img.name}", (0.9, 0.1)) == "train"
                        else "val"
                    )
                )
                out.append(Item(img, plant, True, "fruits360", split))
    return out


def fresh_items(root: str | Path) -> list[Item]:
    """fresh_<name> folders only."""
    out = []
    for folder in sorted(p for p in Path(root).rglob("fresh_*") if p.is_dir()):
        plant = fruit_plant(folder.name)
        if plant is None:
            continue
        out += [
            Item(img, plant, True, "fresh", hash_split(f"{folder.name}/{img.name}"))
            for img in images_in(folder)
        ]
    return out


def fruitnet_items(root: str | Path) -> list[Item]:
    """<Fruit>_Good folders only (not inside a "Mixed" folder)."""
    out = []
    for folder in sorted(p for p in Path(root).rglob("*_Good") if p.is_dir()):
        if "mixed" in str(folder).lower():
            continue
        plant = fruit_plant(folder.name)
        if plant is None:
            continue
        out += [
            Item(img, plant, True, "fruitnet", hash_split(f"{folder.name}/{img.name}"))
            for img in images_in(folder)
        ]
    return out


def mpd_items(root: str | Path) -> list[Item]:
    """Leaf folders "<Plant>___<Class>" of the MPD_PLANTS, healthy and diseased."""
    out = []
    for folder in sorted(p for p in Path(root).rglob("*__*") if p.is_dir()):
        plant_name, _, cls = folder.name.partition("__")
        plant = MPD_PLANTS.get(plant_name.replace("_", " ").strip().lower())
        if plant is None:
            continue
        healthy = cls.strip("_").replace("_", " ").strip().lower() in MPD_HEALTHY
        out += [
            Item(img, plant, healthy, "mpd", hash_split(f"{folder.name}/{img.name}"))
            for img in images_in(folder)
        ]
    return out


# ------------------------------------------------------------- balancing
def cap_items(items: list[Item], caps: dict[str, dict[str, int]], seed: int = 0) -> list[Item]:
    """Keep at most caps[source][split] photos per (source, plant, healthy, split), chosen at
    random but spread over the folders (so one apple variety, or one disease, does not crowd
    out the rest). Sources not in caps are kept whole."""
    groups: dict[tuple, list[Item]] = defaultdict(list)
    for it in items:
        groups[(it.source, it.plant, it.healthy, it.split)].append(it)
    rng = random.Random(seed)
    out = []
    for (source, _, _, split), group in sorted(groups.items(), key=lambda kv: kv[0]):
        cap = caps.get(source, {}).get(split)
        if cap is None or len(group) <= cap:
            out += group
            continue
        by_folder: dict[Path, list[Item]] = defaultdict(list)
        for it in group:
            by_folder[it.path.parent].append(it)
        pools = [rng.sample(v, len(v)) for _, v in sorted(by_folder.items())]
        picked: list[Item] = []
        while len(picked) < cap:  # round robin over folders
            for pool in pools:
                if pool and len(picked) < cap:
                    picked.append(pool.pop())
        out += picked
    return out


def summary(items: list[Item]) -> dict:
    """Counts per split and source, and healthy/diseased per split, for printing."""
    by = Counter((it.split, it.source) for it in items)
    health = Counter((it.split, "healthy" if it.healthy else "diseased") for it in items)
    return {
        "by_source": {f"{s}/{src}": n for (s, src), n in sorted(by.items())},
        "by_health": {f"{s}/{h}": n for (s, h), n in sorted(health.items())},
        "plants": len({it.plant for it in items}),
    }
