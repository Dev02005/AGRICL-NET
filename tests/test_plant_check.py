import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agricl.data.healthy import (
    Item,
    cap_items,
    fresh_items,
    fruit_plant,
    fruitnet_items,
    fruits360_items,
    hash_split,
    mpd_items,
    plantwild_items,
)
from agricl.diagnosis.edge import EdgePredictor
from agricl.diagnosis.plant_check import (
    LABELS,
    OTHER,
    PLANTS,
    PlantCheck,
    PlantChecker,
    combine,
    plant_of_disease,
    read_logits,
    restrict_to_plant,
)

ROOT = Path(__file__).resolve().parent.parent
CLASSES = json.loads((ROOT / "deploy" / "edge_bundle" / "classes.json").read_text())


def logits_for(plant: str, healthy: bool, strength: float = 8.0) -> np.ndarray:
    z = np.zeros(len(LABELS) + 1, np.float32)
    z[LABELS.index(plant)] = strength
    z[-1] = 4.0 if healthy else -4.0
    return z[None]


# ------------------------------------------------------------ plant names
def test_plants_match_plantseg():
    table = ROOT / "data" / "plantseg_classes.csv"
    if not table.exists():
        pytest.skip("data/ is not in the repository")
    with open(table, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["plant"].lower() for r in rows} == set(PLANTS) and len(PLANTS) == 34
    for r in rows:
        assert plant_of_disease(r["disease"]) == r["plant"].lower(), r["disease"]


def test_every_app_class_has_a_plant():
    assert len(CLASSES) == 112
    assert all(plant_of_disease(c) in PLANTS for c in CLASSES)
    assert plant_of_disease("grapevine leafroll disease") == "grape"
    assert plant_of_disease("bell pepper bacterial spot") == "bell pepper"
    assert plant_of_disease("kiwi canker") is None


# --------------------------------------------------------- reading logits
def test_read_logits_known_healthy_plant():
    c = read_logits(logits_for("apple", True), LABELS, 1.0, 0.5, 0.5)
    assert c.plant == "apple" and c.healthy and c.confidence > 0.9 and c.top3[0][0] == "apple"
    assert c.healthy_probability == pytest.approx(1 / (1 + np.exp(-4.0)))


def test_read_logits_other_and_unsure_are_unsupported():
    assert read_logits(logits_for(OTHER, True), LABELS, 1.0, 0.5, 0.5).plant is None
    flat = np.zeros((1, len(LABELS) + 1), np.float32)
    c = read_logits(flat, LABELS, 1.0, 0.5, 0.5)
    assert c.plant is None and c.confidence == pytest.approx(1 / len(LABELS))


def test_read_logits_checks_length():
    with pytest.raises(ValueError):
        read_logits(np.zeros((1, 5)), LABELS, 1.0, 0.5, 0.5)


# ---------------------------------------------------------- the decision
def test_restrict_to_plant_keeps_raw_probabilities():
    names = ["apple scab", "tomato late blight", "apple black rot"]
    out = restrict_to_plant(np.array([0.2, 0.7, 0.1]), names, "apple")
    assert out.tolist() == [0.2, 0.0, 0.1]
    assert restrict_to_plant(np.array([0.5, 0.5, 0.0]), names, "kiwi").tolist() == [0.5, 0.5, 0.0]


def check(plant, healthy, conf=0.9, p=None):
    return PlantCheck(
        plant,
        conf,
        [(plant or OTHER, conf)],
        p if p is not None else (0.9 if healthy else 0.1),
        healthy,
    )


def test_combine_statuses():
    names = ["apple scab", "tomato late blight", "potato late blight"]
    probs = np.array([0.05, 0.85, 0.10])
    assert (
        combine(probs, names, 0.3, 10.0, None).disease == "tomato late blight"
    )  # no check: as before
    # plant not recognised, but lesions and a confident disease: keep the disease
    d = combine(probs, names, 0.3, 10.0, check(None, False))
    assert d.status == "disease" and d.disease == "tomato late blight"
    # plant not recognised and the disease model is not confident: plant not supported
    d = combine(probs, names, 0.9, 10.0, check(None, False))
    assert d.status == "unsupported_plant" and d.disease is None and d.top3 == []
    # plant not recognised and no lesions: plant not supported, not "uncertain"
    d = combine(probs, names, 0.3, 0.1, check(None, False))
    assert d.status == "unsupported_plant"
    # plant not recognised but judged healthy: never a disease name
    d = combine(probs, names, 0.3, 10.0, check(None, True))
    assert d.status == "unsupported_plant" and d.disease is None
    d = combine(probs, names, 0.3, 10.0, check("apple", True))
    assert d.status == "healthy" and d.disease is None and "apple" in d.message
    # potato leaf: tomato late blight must not be named, and confidence 0.10 is below the threshold
    d = combine(probs, names, 0.3, 10.0, check("potato", False))
    assert d.status == "unknown" and [n for n, _ in d.top3] == ["potato late blight"]
    d = combine(probs, names, 0.05, 10.0, check("potato", False))
    assert d.status == "disease" and d.disease == "potato late blight"


class FakeModel:
    def __init__(self, out):
        self.out, self.calls = out, []

    def __call__(self, x):
        self.calls.append(x.shape)
        return self.out


def test_plant_checker_runs_model_on_whole_photo():
    m = FakeModel(logits_for("banana", False))
    c = PlantChecker(m, LABELS, 1.0, 0.5, 0.5, img_size=64)(
        Image.new("RGB", (120, 80), (200, 200, 50))
    )
    assert m.calls == [(1, 3, 64, 64)] and c.plant == "banana" and not c.healthy


# ------------------------------------------------- edge predictor + check
def leaf_photo():
    a = np.zeros((200, 300, 3), np.uint8)
    a[:] = (130, 100, 70)
    a[:, :225] = (40, 160, 40)
    a[60:120, 60:120] = (120, 80, 30)
    return Image.fromarray(a)


def lesion_model(x):
    return np.where(np.arange(x.shape[-1])[None, :] < x.shape[-1] // 4, 5.0, -5.0)[
        None, None
    ].astype(np.float32) * np.ones((1, 1, x.shape[-2], 1), np.float32)


def predictor(plant, healthy):
    names = ["apple scab", "tomato late blight", "potato late blight"]
    return EdgePredictor(
        lesion_model=lesion_model,
        classifier=lambda x: np.array([[0.0, 5.0, 3.0]], np.float32),
        classes=names,
        threshold=0.05,
        lesion_size=64,
        plant_checker=PlantChecker(FakeModel(logits_for(plant, healthy)), LABELS, 1.0, 0.5, 0.5),
    )


def test_edge_predictor_healthy_photo():
    d = predictor("tomato", True).diagnose(leaf_photo())
    assert d.decision.status == "healthy" and d.plant.plant == "tomato"
    assert d.advice.disease_type == "healthy" and "plant_check" in d.timings


def test_edge_predictor_limits_diseases_to_plant():
    d = predictor("potato", False).diagnose(leaf_photo())
    assert d.decision.status == "disease" and d.decision.disease == "potato late blight"


def test_edge_predictor_unsupported_plant():
    d = predictor(OTHER, True).diagnose(leaf_photo())
    assert d.decision.status == "unsupported_plant" and d.plant.plant is None


def test_edge_predictor_without_check_is_unchanged():
    p = EdgePredictor(
        lesion_model=lesion_model,
        classifier=lambda x: np.array([[0.0, 5.0, 3.0]], np.float32),
        classes=["apple scab", "tomato late blight", "potato late blight"],
        threshold=0.05,
        lesion_size=64,
    )
    d = p.diagnose(leaf_photo())
    assert d.plant is None and d.decision.disease == "tomato late blight"


# ------------------------------------------------------------ photo lists
@pytest.mark.parametrize(
    "folder, plant",
    [
        ("Apple Red 1", "apple"),
        ("Apple Golden 2", "apple"),
        ("Pineapple 1", OTHER),
        ("Kiwi 1", OTHER),
        ("Pepper Red 1", "bell pepper"),
        ("fresh_capsicum", "bell pepper"),
        ("fresh_bitter_gourd", OTHER),
        ("Lime_Good", "citrus"),
        ("Orange_Good", "citrus"),
        ("Grapefruit Pink 1", "citrus"),
        ("Grape White 2", "grape"),
        ("Tomato Cherry Red 1", "tomato"),
        ("Corn Husk 1", "corn"),
        ("Pomegranate_Good", OTHER),
        ("Potato Sweet 1", None),
        ("Pepino 1", None),
    ],
)
def test_fruit_plant(folder, plant):
    assert fruit_plant(folder) == plant


def test_hash_split_is_stable_and_spread():
    names = [f"img_{i}.jpg" for i in range(2000)]
    splits = [hash_split(n) for n in names]
    assert splits == [hash_split(n) for n in names]
    assert 0.75 < splits.count("train") / 2000 < 0.85 and splits.count("test") > 100


def touch_images(folder: Path, n: int):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (8, 8)).save(folder / f"{i}.jpg")


def test_plantwild_items_keeps_healthy_leaves_only(tmp_path):
    touch_images(tmp_path / "images" / "apple leaf", 2)
    touch_images(tmp_path / "images" / "bell pepper leaf", 1)
    touch_images(tmp_path / "images" / "apple scab", 1)
    touch_images(tmp_path / "images" / "maple leaf", 1)
    (tmp_path / "trainval.txt").write_text(
        "\n".join(
            [
                "apple leaf/0.jpg=1=1",
                "apple leaf/1.jpg=1=0",
                "bell pepper leaf/0.jpg=5=2",
                "apple scab/0.jpg=2=1",
                "maple leaf/0.jpg=9=1",
                "apple leaf/missing.jpg=1=1",
            ]
        )
    )
    items = plantwild_items(tmp_path)
    got = sorted((it.plant, it.split, it.healthy) for it in items)
    assert got == [
        ("apple", "test", True),
        ("apple", "train", True),
        ("bell pepper", "val", True),
        ("maple", "train", True),
    ]


def test_fruit_sources(tmp_path):
    f360 = tmp_path / "f360" / "fruits-360_100x100" / "fruits-360"
    touch_images(f360 / "Training" / "Apple Red 1", 20)
    touch_images(f360 / "Training" / "Potato Sweet 1", 3)
    touch_images(f360 / "Test" / "Kiwi 1", 2)
    items = fruits360_items(tmp_path / "f360")
    assert {it.plant for it in items} == {"apple", OTHER}
    assert {it.split for it in items if it.plant == OTHER} == {"test"}
    assert {it.split for it in items if it.plant == "apple"} <= {"train", "val"}

    touch_images(tmp_path / "fresh" / "fresh_apple", 3)
    touch_images(tmp_path / "fresh" / "stale_apple", 3)
    assert [it.healthy for it in fresh_items(tmp_path / "fresh")] == [True] * 3

    net = tmp_path / "net" / "Processed Images_Fruits"
    touch_images(net / "Good Quality_Fruits" / "Banana_Good", 2)
    touch_images(net / "Bad Quality_Fruits" / "Banana_Bad", 2)
    touch_images(net / "Mixed Qualit_Fruits" / "Banana_Good", 2)
    items = fruitnet_items(tmp_path / "net")
    assert len(items) == 2 and all(it.plant == "banana" and it.healthy for it in items)


def test_mpd_items_keeps_our_plants_healthy_and_diseased(tmp_path):
    root = tmp_path / "mpd" / "dataset"
    for name in (
        "Wheat___healthy",
        "Wheat___brown_rust",
        "Cucumber___Healthy_leaf",
        "Rice___Healthy",
        "Tomato___healthy",
        "Corn___Common_rust",
        "Bottle_gourd___fresh_leaf",
        "Chili__healthy",
        "Onion___Healthy",
    ):
        touch_images(root / name, 2)
    items = mpd_items(tmp_path / "mpd")
    got = sorted({(it.plant, it.healthy) for it in items})
    assert got == [("cucumber", True), ("rice", True), ("wheat", False), ("wheat", True)]
    assert len(items) == 8 and {it.source for it in items} == {"mpd"}
    assert {it.split for it in items} <= {"train", "val", "test"}


def test_cap_items_caps_healthy_and_diseased_separately():
    items = [
        Item(Path(f"/w/{h}/{i}.jpg"), "wheat", h == "ok", "mpd", "train")
        for h in ("ok", "rust")
        for i in range(50)
    ]
    out = cap_items(items, {"mpd": {"train": 20}})
    assert sum(it.healthy for it in out) == 20 and sum(not it.healthy for it in out) == 20


def test_cap_items_spreads_over_folders():
    items = [
        Item(Path(f"/d/{folder}/{i}.jpg"), "apple", True, "fruits360", "train")
        for folder in ("a", "b", "c")
        for i in range(50)
    ]
    items += [Item(Path(f"/p/{i}.jpg"), "apple", False, "plantseg", "train") for i in range(70)]
    out = cap_items(items, {"fruits360": {"train": 30}})
    fr = [it for it in out if it.source == "fruits360"]
    assert len(fr) == 30 and {it.path.parent.name for it in fr} == {"a", "b", "c"}
    assert sum(it.source == "plantseg" for it in out) == 70
