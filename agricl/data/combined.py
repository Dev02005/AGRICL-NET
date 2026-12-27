"""Our own combined dataset: one folder of photos and one table, built from seven public datasets.

    <root>/dataset.csv      one row per photo, the FIELDS below
    <root>/images/          the photos
    <root>/masks/           diseased area, 0 / 255 (PlantSeg and PDSNets photos)
    <root>/leaf_masks/      leaf area, 0 / 255 (PDSNets only)
    <root>/summary.json     counts, and what was removed

lesion_marks says what can be learned from a photo:
    yes      the diseased area was marked by people (mask file)
    healthy  healthy photo: the diseased area is known to be empty
    no       diseased, but nobody marked where: never used to train or score the lesion model

Splits: train, val, test, unseen (the three held-out diseases) and unseen_leaf (PDSNets, the same three
diseases with a true leaf mask). A photo that also appears in a held-out part is removed from training,
also when the other copy has another disease name. Held-out photos are never removed, so scores stay
comparable with the earlier notebooks.

For our own training only. PlantWild's licence (CC BY-NC-ND) does not allow sharing changed copies.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..diagnosis.plant_check import plant_of_disease
from . import pdsnets
from .healthy import Item
from .plantseg import Record, load_lesion_mask, load_records, open_photo, split_seen_unseen

FIELDS = (
    "id",
    "image",
    "mask",
    "leaf_mask",
    "plant",
    "disease",
    "health",
    "lesion_marks",
    "lesion_percent",
    "split",
    "class_index",
    "label_conflict",
    "copy_removed",
    "source",
    "source_file",
    "source_url",
    "license",
    "width",
    "height",
)
SOURCES = {  # name -> (link, licence)
    "plantseg": ("https://zenodo.org/records/17719108", "CC BY-NC 4.0"),
    "pdsnets": ("https://www.kaggle.com/datasets/alexzcheny/testdataset", "CC BY-NC 4.0"),
    "plantwild": ("https://huggingface.co/datasets/uqtwei2/PlantWild", "CC BY-NC-ND 4.0"),
    "fruits360": ("https://www.kaggle.com/datasets/moltean/fruits", "CC BY-SA 4.0"),
    "fresh": (
        "https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables",
        "CC0",
    ),
    "fruitnet": (
        "https://www.kaggle.com/datasets/shashwatwork/fruitnet-indian-fruits-dataset-with-quality",
        "CC BY-SA 4.0",
    ),
    "mpd": ("https://www.kaggle.com/datasets/samareshkumar/multipleplantdiseases", "CC0"),
}
HELD_OUT = ("test", "unseen", "unseen_leaf")
# Photo fingerprints differing in at most this many of 256 bits are the same photo. Checked by eye on
# PlantSeg pairs: right up to 32, first wrong pair (two fruits on white) at 33.
SAME_PHOTO = 24
# Fruits-360 shows one fruit turning on white: neighbouring frames look alike on purpose, and it has its own split.
NO_DUPLICATE_CHECK = ("fruits360",)


@dataclass
class Photo:
    path: Path
    plant: str
    disease: str  # "" for healthy photos
    healthy: bool
    split: str
    source: str
    mask: Path | None = None  # PlantSeg annotation or PDSNets label
    class_index: int | None = None  # PlantSeg disease number
    url: str = ""
    conflict: bool = False  # a removed copy had another disease name
    copy_removed: bool = (
        False  # a copy was removed: models trained on the original datasets may have seen it
    )


# ------------------------------------------------------------------ sources
def is_held_out(plant: str, disease: str) -> bool:
    """The three held-out diseases, also under the names other datasets use."""
    d = disease.lower().replace("_", " ")
    return (
        (plant == "wheat" and bool(re.search(r"stripe|yellow rust", d)))
        or (plant == "soybean" and "bacterial blight" in d)
        or (plant == "apple" and "rust" in d)
    )


def plantseg_photos(root: str | Path) -> list[Photo]:
    with open(Path(root) / "Metadata.csv", encoding="utf-8-sig", newline="") as f:
        urls = {r["Name"]: r["URL"] for r in csv.DictReader(f)}
    seen, unseen = split_seen_unseen(load_records(root))
    return [
        Photo(
            r.image,
            r.plant.lower(),
            r.disease,
            False,
            split or r.split,
            "plantseg",
            r.mask,
            r.index,
            urls.get(r.image.name, ""),
        )
        for recs, split in ((seen, ""), (unseen, "unseen"))
        for r in recs
    ]


def pdsnets_photos(root: str | Path) -> list[Photo]:
    return [
        Photo(
            r.image,
            plant_of_disease(r.disease),
            r.disease,
            False,
            "unseen_leaf",
            "pdsnets",
            r.label,
        )
        for r in pdsnets.load_records(root)
    ]


def item_photos(items: list[Item]) -> list[Photo]:
    """Photos from the healthy sources (agricl.data.healthy). PlantSeg items are skipped: use
    plantseg_photos."""
    out = []
    for it in items:
        if it.source == "plantseg":
            continue
        cls = it.path.parent.name.partition("__")[2].strip("_").replace("_", " ").lower()
        disease = "" if it.healthy else f"{it.plant} {cls}"
        split = "unseen" if disease and is_held_out(it.plant, disease) else it.split
        out.append(Photo(it.path, it.plant, disease, it.healthy, split, it.source))
    return out


# --------------------------------------------------------------- duplicates
def fingerprint(img: Image.Image) -> np.ndarray:
    """256 bits: is each cell of a 17 x 16 gray copy brighter than its left neighbour?"""
    a = np.asarray(img.convert("L").resize((17, 16), Image.BILINEAR), np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1]).view(np.uint64)


def find_duplicates(
    photos: list[Photo], prints: np.ndarray, limit: int = SAME_PHOTO
) -> dict[int, int]:
    """index of a photo to remove -> index of the copy that stays. Held-out photos always stay; then validation
    wins over training, and the earlier photo over the later one. Marks conflicting disease names.
    """
    rank = {"val": 1, "train": 2}
    order = sorted(
        (i for i, p in enumerate(photos) if p.source not in NO_DUPLICATE_CHECK),
        key=lambda i: (rank.get(photos[i].split, 0), i),
    )
    kept, n, removed = np.empty((len(order), 4), np.uint64), 0, {}
    kept_ids: list[int] = []
    for i in order:
        if photos[i].split not in HELD_OUT and n:
            d = np.bitwise_count(kept[:n] ^ prints[i]).sum(1)
            j = int(d.argmin())
            if d[j] <= limit:
                keep = kept_ids[j]
                removed[i] = keep
                for k in np.flatnonzero(d <= limit):  # the same test photo can be there twice
                    other = photos[kept_ids[k]]
                    other.copy_removed = True
                    other.conflict |= photos[i].disease.lower() != other.disease.lower()
                continue
        kept[n] = prints[i]
        kept_ids.append(i)
        n += 1
    return removed


# -------------------------------------------------------------------- build
def _save_photo(p: Photo, dst: Path, max_side: int) -> tuple[int, int]:
    """PlantSeg and PDSNets photos are copied unchanged (their masks must fit exactly); others
    get at most max_side."""
    with Image.open(p.path) as raw:
        upright = raw.getexif().get(0x0112, 1) == 1
        size, plain = raw.size, raw.format == "JPEG"
    if p.source == "pdsnets" or (p.mask is not None and upright and plain):
        shutil.copyfile(p.path, dst)
        return size
    img = open_photo(p.path)
    if p.mask is None:
        img.thumbnail((max_side, max_side), Image.BICUBIC)
    img.save(dst, quality=95 if p.mask is not None else 92)
    return img.size


def _write_one(job: tuple[int, Photo], root: Path, max_side: int) -> dict:
    n, p = job
    name = f"{p.source}_{n:05d}"
    row = dict.fromkeys(FIELDS, "")
    w, h = _save_photo(p, root / "images" / f"{name}.jpg", max_side)
    link, licence = SOURCES[p.source]
    row.update(
        id=name,
        image=f"images/{name}.jpg",
        plant=p.plant,
        disease=p.disease,
        health="healthy" if p.healthy else "diseased",
        split=p.split,
        source=p.source,
        source_file=f"{p.path.parent.name}/{p.path.name}",
        source_url=p.url or link,
        license=licence,
        width=w,
        height=h,
        label_conflict=int(p.conflict),
        copy_removed=int(p.copy_removed),
        class_index="" if p.class_index is None else p.class_index,
    )
    if p.healthy:
        row.update(lesion_marks="healthy", lesion_percent=0)
    elif p.mask is None:
        row["lesion_marks"] = "no"
    else:
        if p.source == "pdsnets":
            label = pdsnets.load_label(pdsnets.PdsRecord(p.path, p.mask, p.disease))
            lesion = label == pdsnets.SPOT
            row["leaf_mask"] = f"leaf_masks/{name}.png"
            Image.fromarray(((label > 0) * 255).astype(np.uint8)).save(root / row["leaf_mask"])
        else:
            lesion = load_lesion_mask(Record(p.path, p.mask, 0, "", "", "", 0.0)) > 0
        row.update(
            mask=f"masks/{name}.png",
            lesion_marks="yes",
            lesion_percent=round(100 * float(lesion.mean()), 4),
        )
        Image.fromarray((lesion * 255).astype(np.uint8)).save(root / row["mask"])
    return row


def build(photos: list[Photo], root: str | Path, max_side: int = 1024, workers: int = 8) -> dict:
    """Remove duplicates and write the dataset. Returns the summary."""
    root = Path(root)
    if (root / "dataset.csv").exists():
        raise FileExistsError(f"{root} already holds a dataset: use a new folder")
    for d in ("images", "masks", "leaf_masks"):
        (root / d).mkdir(parents=True, exist_ok=True)

    def look(p: Photo):
        try:
            return fingerprint(open_photo(p.path))
        except Exception:
            return None  # unreadable file

    with ThreadPoolExecutor(workers) as ex:
        prints = list(ex.map(look, photos))
        ok = [i for i, x in enumerate(prints) if x is not None]
        unreadable = len(photos) - len(ok)
        photos = [photos[i] for i in ok]
        prints = np.stack([prints[i] for i in ok])
        removed = find_duplicates(photos, prints)
        why = Counter(
            f"{photos[i].source} {photos[i].split} photo, copy in {photos[j].split}"
            for i, j in removed.items()
        )
        keep = [p for i, p in enumerate(photos) if i not in removed]
        rows = list(ex.map(lambda job: _write_one(job, root, max_side), enumerate(keep, 1)))
    with open(root / "dataset.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "photos": len(rows),
        "found": len(ok) + unreadable,
        "unreadable": unreadable,
        "duplicates_removed": len(removed),
        "removed_by_reason": dict(sorted(why.items())),
        **counts(rows),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def counts(rows: list[dict]) -> dict:
    def by(*keys):
        c = Counter(" / ".join(r[k] for k in keys) for r in rows)
        return dict(sorted(c.items()))

    return {
        "plants": len({r["plant"] for r in rows if r["plant"] != "other"}),
        "diseases_with_marks": len(
            {r["disease"].lower() for r in rows if r["lesion_marks"] == "yes"}
        ),
        "by_split": by("split"),
        "by_source": by("source"),
        "by_marks": by("lesion_marks"),
        "by_split_and_marks": by("split", "lesion_marks"),
    }


# --------------------------------------------------------------------- read
def load_rows(root: str | Path) -> list[dict]:
    with open(Path(root) / "dataset.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def copied_photos(root: str | Path) -> set[str]:
    """Photo names whose copy was removed. A model trained on plain PlantSeg (notebook 01) may
    know them."""
    return {Path(r["image"]).name for r in load_rows(root) if r["copy_removed"] == "1"}


def lesion_splits(
    root: str | Path, limit: int = 0, healthy_val: int = 200, healthy_test: int = 500, seed: int = 0
) -> dict:
    """The splits agricl.training.train_lesion_v2 trains and scores on. Photos without marks are
    left out."""
    root, rng = Path(root), random.Random(seed)
    out: dict[str, list] = {
        k: []
        for k in (
            "train",
            "val",
            "test_seen",
            "unseen",
            "healthy_train",
            "healthy_val",
            "healthy_test",
        )
    }
    for r in load_rows(root):
        if r["lesion_marks"] == "healthy":
            out[f"healthy_{r['split']}"].append(root / r["image"])
        elif r["lesion_marks"] == "yes" and r["split"] != "unseen_leaf":
            key = "test_seen" if r["split"] == "test" else r["split"]
            out[key].append(
                Record(
                    root / r["image"],
                    root / r["mask"],
                    int(r["class_index"]),
                    r["plant"],
                    r["disease"],
                    r["split"],
                    float(r["lesion_percent"]) / 100,
                )
            )
    for k, cap in (("healthy_val", healthy_val), ("healthy_test", healthy_test)):
        out[k] = rng.sample(out[k], min(len(out[k]), cap))
    if limit:
        out = {k: rng.sample(v, min(len(v), limit)) for k, v in out.items()}
    return out
