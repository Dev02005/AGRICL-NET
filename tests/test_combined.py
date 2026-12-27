import json

import numpy as np
import pytest
from PIL import Image

from agricl.data.combined import (
    FIELDS,
    Photo,
    build,
    copied_photos,
    fingerprint,
    is_held_out,
    item_photos,
    lesion_splits,
    load_rows,
    pdsnets_photos,
    plantseg_photos,
)
from agricl.data.healthy import Item

HEADER = "Name,Index,Plant,Disease,Resolution,Label file,Mask ratio,URL,License,Split\n"


def scene(seed, size=(96, 80)):
    """A smooth random photo: different seeds look different, a resized copy looks the same."""
    a = np.random.default_rng(seed).integers(0, 255, (6, 6, 3), np.uint8)
    return Image.fromarray(a).resize(size, Image.BICUBIC)


@pytest.fixture
def sources(tmp_path):
    ps, lines = tmp_path / "plantseg", [HEADER]
    rows = [
        (1, "Training", "Wheat", "wheat leaf rust"),
        (2, "Validation", "Wheat", "wheat leaf rust"),
        (3, "Test", "Wheat", "wheat leaf rust"),
        (3, "Training", "Garlic", "garlic rust"),  # copy of a test photo
        (1, "Training", "Garlic", "garlic rust"),  # copy inside training, other name
        (4, "Training", "Apple", "apple rust"),
        (4, "Training", "Wheat", "wheat stem rust"),
    ]  # copy of a held-out one
    for i, (seed, split, plant, disease) in enumerate(rows):
        sd = {"Training": "train", "Validation": "val", "Test": "test"}[split]
        for k in ("images", "annotations"):
            (ps / k / sd).mkdir(parents=True, exist_ok=True)
        size = (96, 80) if i != 3 else (60, 50)
        scene(seed, size).save(ps / "images" / sd / f"p{i}.jpg", quality=95)
        m = np.zeros(size[::-1], np.uint8)
        m[: size[1] // 2] = 5
        Image.fromarray(m).save(ps / "annotations" / sd / f"m{i}.png")
        lines.append(f"p{i}.jpg,4,{plant},{disease},x,m{i}.png,0.5,http://x/{i},CC-BY-NC,{split}\n")
    (ps / "Metadata.csv").write_text("".join(lines), encoding="utf-8")

    pds = tmp_path / "pds" / "wheat_stripe_rust"
    pds.mkdir(parents=True)
    scene(10, (64, 64)).save(pds / "a.jpg")
    lab = np.zeros((64, 64), np.uint8)
    lab[:32], lab[:16] = 128, 255
    Image.fromarray(lab).save(pds / "a_label.png")

    items = []
    for seed, folder, healthy, split in (
        (20, "Wheat___healthy", True, "train"),
        (21, "Wheat___brown_rust", False, "train"),
        (22, "Wheat___yellow_rust", False, "train"),
        (23, "Wheat___healthy", True, "test"),
    ):
        d = tmp_path / "mpd" / folder
        d.mkdir(parents=True, exist_ok=True)
        scene(seed, (2000, 1000)).save(d / f"{seed}.png")
        items.append(Item(d / f"{seed}.png", "wheat", healthy, "mpd", split))
    (tmp_path / "mpd" / "broken.png").write_bytes(b"not a photo")
    items.append(Item(tmp_path / "mpd" / "broken.png", "wheat", True, "mpd", "train"))
    return plantseg_photos(ps) + pdsnets_photos(tmp_path / "pds") + item_photos(items)


def test_build(sources, tmp_path):
    root = tmp_path / "out"
    s = build(sources, root, max_side=100, workers=2)
    rows = load_rows(root)
    assert tuple(rows[0]) == FIELDS and s["photos"] == len(rows) == 9 and s["unreadable"] == 1
    assert s["duplicates_removed"] == 3 and json.loads((root / "summary.json").read_text()) == s
    ps = {r["source_file"]: r for r in rows if r["source"] == "plantseg"}
    assert set(ps) == {
        "train/p0.jpg",
        "val/p1.jpg",
        "test/p2.jpg",
        "train/p5.jpg",
    }  # held-out photos all kept
    assert ps["train/p5.jpg"]["split"] == "unseen" and ps["train/p0.jpg"]["label_conflict"] == "1"
    assert (
        ps["val/p1.jpg"]["label_conflict"] == "0"
        and ps["test/p2.jpg"]["source_url"] == "http://x/2"
    )
    assert copied_photos(root) == {
        ps[k]["image"][7:] for k in ("train/p0.jpg", "test/p2.jpg", "train/p5.jpg")
    }
    for r in rows:
        img = Image.open(root / r["image"])
        assert img.size == (int(r["width"]), int(r["height"])) and r["license"]
        if r["mask"]:
            assert Image.open(root / r["mask"]).size == img.size
        assert bool(r["mask"]) == (r["lesion_marks"] == "yes")
    pds = next(r for r in rows if r["source"] == "pdsnets")
    assert (pds["plant"], pds["split"], float(pds["lesion_percent"])) == (
        "wheat",
        "unseen_leaf",
        25,
    )
    assert np.asarray(Image.open(root / pds["leaf_mask"])).mean() == pytest.approx(127.5)
    mpd = {r["disease"]: r for r in rows if r["source"] == "mpd"}
    assert (
        mpd["wheat brown rust"]["lesion_marks"] == "no"
        and mpd["wheat yellow rust"]["split"] == "unseen"
    )
    assert max(int(mpd["wheat brown rust"][k]) for k in ("width", "height")) == 100
    with pytest.raises(FileExistsError):
        build(sources, root)


def test_lesion_splits_use_only_known_marks(sources, tmp_path):
    build(sources, tmp_path / "out", max_side=100, workers=2)
    s = lesion_splits(tmp_path / "out")
    assert {k: len(v) for k, v in s.items()} == {
        "train": 1,
        "val": 1,
        "test_seen": 1,
        "unseen": 1,
        "healthy_train": 1,
        "healthy_val": 0,
        "healthy_test": 1,
    }
    assert s["train"][0].lesion_ratio == pytest.approx(0.5) and s["train"][0].index == 4


def test_held_out_names():
    assert is_held_out("wheat", "wheat Yellow_Rust") and is_held_out("wheat", "wheat stripe rust")
    assert is_held_out("apple", "cedar apple rust") and is_held_out(
        "soybean", "soybean bacterial blight"
    )
    assert not is_held_out("wheat", "wheat brown rust") and not is_held_out(
        "rice", "rice bacterial blight"
    )


def test_fingerprint_same_photo_resized_and_recompressed(tmp_path):
    a = scene(1, (400, 300))
    a.resize((170, 128)).save(tmp_path / "small.jpg", quality=60)
    diff = lambda x, y: int(np.bitwise_count(fingerprint(x) ^ fingerprint(y)).sum())  # noqa: E731
    assert diff(a, Image.open(tmp_path / "small.jpg")) <= 24 < diff(a, scene(2, (400, 300)))


def test_fruits360_frames_are_not_treated_as_duplicates(tmp_path):
    photos = []
    for i in range(3):
        scene(1).save(tmp_path / f"{i}.jpg")
        photos.append(Photo(tmp_path / f"{i}.jpg", "apple", "", True, "train", "fruits360"))
    assert build(photos, tmp_path / "out")["photos"] == 3
