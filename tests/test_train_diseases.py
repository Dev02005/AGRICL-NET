import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from agricl.data.combined import FIELDS
from agricl.training.train_diseases import (
    DiseaseConfig,
    TrainPhotos,
    box_dice,
    box_masks,
    dice_table,
    finish,
    mark_in,
    mix,
    plantwild_classes,
    prepare,
    print_results,
    spot_boxes,
    task,
    tight_box,
    train,
    view_scores,
)

COLOURS = {"apple scab": (200, 40, 40), "rice blast": (40, 200, 40), "apple rust": (40, 40, 200)}


class Colours(torch.nn.Module):
    """Mean and spread of the colours, then a linear layer."""

    def __init__(self, n, name="", pretrained=True, drop_path=0.0):
        super().__init__()
        self.head = torch.nn.Linear(6, n)

    def forward(self, x):
        return self.head(torch.cat([x.mean((2, 3)), x.std((2, 3))], 1))


def photo(colour, rng, size=(60, 48)):
    """A noisy colour with a dark lesion, and the lesion's mask."""
    w, h = size
    small = rng.integers(-35, 36, (8, 8, 1))
    a = np.asarray(
        Image.fromarray((np.array(colour) + small).clip(0, 255).astype(np.uint8)).resize(
            size, Image.BICUBIC
        )
    ).copy()
    m = np.zeros((h, w), np.uint8)
    y, x = rng.integers(4, h - 20), rng.integers(4, w - 20)
    m[y : y + 14, x : x + 14] = 255
    a[m > 0] //= 4
    return Image.fromarray(a), Image.fromarray(m)


@pytest.fixture
def data(tmp_path):
    """A small combined dataset (24 + 6 + 6 photos of each disease) and a PlantWild folder."""
    rng, root, rows = np.random.default_rng(0), tmp_path / "set", []
    for d in ("images", "masks"):
        (root / d).mkdir(parents=True)
    for disease, colour in COLOURS.items():
        for i in range(36):
            split = "train" if i < 24 else "val" if i < 30 else "test"
            n = f"plantseg_{len(rows):05d}"
            img, mask = photo(colour, rng)
            img.save(root / "images" / f"{n}.jpg", quality=95)
            mask.save(root / "masks" / f"{n}.png")
            rows.append(
                dict.fromkeys(FIELDS, "")
                | dict(
                    id=n,
                    image=f"images/{n}.jpg",
                    mask=f"masks/{n}.png",
                    plant=disease.split()[0],
                    disease=disease,
                    source="plantseg",
                    split="unseen" if disease == "apple rust" else split,
                    source_file=f"{split}/{n}.jpg",
                    copy_removed=int(i == 35),
                )
            )
    # a held-out training photo that is also a test photo
    twin = root / "images" / "plantseg_00072.jpg"
    twin.write_bytes((root / "images" / "plantseg_00107.jpg").read_bytes())
    with open(root / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    pw = tmp_path / "plantwild" / "images"
    for folder in ("Apple_Scab", "apple rust", "apple leaf"):
        (pw / folder).mkdir(parents=True)
        for i in range(3):
            photo((180, 90, 60), rng)[0].save(pw / folder / f"{i}.png")
    (pw / "Apple_Scab" / "copy.jpg").write_bytes(
        (root / "images" / "plantseg_00033.jpg").read_bytes()
    )  # a test photo
    (pw / "Apple_Scab" / "broken.jpg").write_bytes(b"no photo")
    info = prepare(root, tmp_path / "samples.json", tmp_path / "plantwild", workers=2)
    return tmp_path, info, json.loads((tmp_path / "samples.json").read_text())


def config(root, job, **kw):
    base = dict(
        img_size=32,
        batch_size=8,
        accumulate=2,
        epochs=6,
        lr=0.05,
        workers=0,
        ema=0.9,
        weight_decay=0.0,
        part_epochs=0,
    )
    return DiseaseConfig(str(root / "samples.json"), str(root / "out"), job=job, **base | kw)


def dark(img):
    return (np.asarray(img.convert("RGB"), int).max(2) < 62).astype(np.uint8)


def test_prepare_drops_copies_and_keeps_every_test_photo(data):
    _, info, samples = data
    assert info["unreadable"] == 1 and info["matched"] == {"Apple_Scab": "apple scab"}
    assert info["copies"] == {
        "plantseg train photo, copy in test": 1,
        "plantwild train photo, copy in test": 1,
    }
    names = {s["name"] for s in samples}
    assert (
        "plantseg_00072.jpg" not in names and {"plantseg_00107.jpg", "plantseg_00033.jpg"} <= names
    )
    assert (
        sum(s["split"] == "test" for s in samples) == 18
        and sum(s["split"] == "val" for s in samples) == 18
    )
    assert sum(s["source"] == "plantwild" for s in samples) == 3
    assert all("small" in s["image"] for s in samples if s["split"] == "train")
    assert not any("small" in s["image"] for s in samples if s["split"] != "train")


def test_plantwild_names_match_only_the_same_disease():
    diseases = [
        "wheat bacterial leaf streak (black chaff)",
        "apple scab",
        "apple rust",
        "wheat stripe rust",
    ]
    got = plantwild_classes(
        [
            "wheat bacterial leaf streak",
            "Apple_scab",
            "apple rust",
            "wheat stripe rust",
            "apple",
            "apple leaf",
        ],
        diseases,
    )
    assert got == {"wheat bacterial leaf streak": diseases[0], "Apple_scab": "apple scab"}


def test_only_the_paper_jobs_see_the_held_out_diseases(data):
    _, _, samples = data
    for job in ("fair", "control"):
        tr, va, te, names = task(samples, job)
        assert (
            names == sorted(COLOURS) and {s["source"] for s in tr} == {"plantseg"} and len(te) == 18
        )
    for job in ("main", "old"):
        tr, va, te, names = task(samples, job)
        assert (
            names == ["apple scab", "rice blast"]
            and not any(s["held"] for s in tr + va + te)
            and len(te) == 12
        )
    assert {s["source"] for s in task(samples, "main")[0]} == {"plantseg", "plantwild"}


def test_training_photos_have_the_right_shape_and_label(data):
    _, _, samples = data
    tr, _, _, names = task(samples, "main")
    for share in (0.0, 1.0):
        ds = TrainPhotos(tr, names, 32, share)
        for i in (0, len(ds) - 1):  # with and without a lesion mask
            x, y = ds[i]
            assert x.shape == (3, 32, 32) and names[y] == tr[i]["disease"]


def test_mix_keeps_labels_adding_up_to_one():
    rng = np.random.default_rng(0)
    x, y = torch.arange(4.0).view(4, 1, 1, 1).expand(4, 3, 16, 16), torch.eye(4)
    assert mix(x, y, rng, 0.0)[0] is x
    for _ in range(30):
        mx, my = mix(x, y, rng, 1.0)
        assert torch.allclose(my.sum(1), torch.ones(4))
        # the label says how much of each photo is in the picture
        assert torch.allclose(mx[:, 0].mean((1, 2)), my @ torch.arange(4.0), atol=1e-4)
    assert torch.equal(x[2], torch.full((3, 16, 16), 2.0))  # the photos themselves are not changed


def test_boxes_and_marking_inside_them():
    m = np.zeros((40, 60), np.uint8)
    m[5:15, 10:20] = m[25:29, 40:44] = 1
    m[39, 59] = 1  # a speck
    assert tight_box(m) == (10, 5, 60, 40) and tight_box(m * 0) is None
    assert (
        spot_boxes(m, min_share=0.001) == [(10, 5, 20, 15), (40, 25, 44, 29)]
        and len(spot_boxes(m, most=1)) == 1
    )
    seen = []
    full = mark_in(
        [(10, 5, 20, 15), (50, 30, 60, 40)],
        Image.new("RGB", (60, 40)),
        lambda im: seen.append(im.size) or np.ones(im.size[::-1], np.uint8),
    )
    assert seen == [(12, 12), (11, 11)]  # margin on every side, but not beyond the photo
    assert full.sum() == 200 and full[5:15, 10:20].all() and full[30:, 50:].all()


def test_box_masks_say_what_the_box_gives_away():
    img, true = Image.new("RGB", (60, 40), (200, 200, 200)), np.zeros((40, 60), np.uint8)
    true[5:15, 10:20] = true[25:35, 40:50] = 1
    blind = box_masks(img, true, lambda im: np.zeros(im.size[::-1], np.uint8))
    assert not any(blind[k].any() for k in ("photo", "own_box", "true_box", "true_boxes"))
    assert (blind["fill_boxes"] == true).all() and blind["fill_box"].sum() == 40 * 30


def test_view_scores_average_whole_and_own():
    y = np.array([0, 1])
    z = {
        "whole": np.array([[5.0, 0, 0], [0, 0, 1]]),
        "own": np.array([[0, 1.0, 0], [0, 9, 0]]),
        "true": np.eye(3)[:2],
    }
    s = view_scores(z, y, 3)
    assert (s["whole"]["top1"], s["own"]["top1"], s["both"]["top1"], s["true"]["top1"]) == (
        0.5,
        0.5,
        1.0,
        1.0,
    )
    assert view_scores(z, y, 3, np.array([True, False]))["whole"] == s["whole"] | {
        "photos": 1,
        "top1": 1.0,
        "top3": 1.0,
        "top5": 1.0,
        "macro_f1": 1.0,
    }


def test_all_jobs_from_photos_to_table(data, capsys):
    root, _, samples = data
    out = root / "out"
    for k in (0, 1):
        box_dice(config(root, "boxes", shard=k, shards=2), mark=dark)
    d = dice_table(out)
    assert (
        d["test"]["photo"]["images"] == 12
        and d["test_no_copies"]["photo"]["images"] == 10
        and d["held_out"]["photo"]["images"] == 35
    )
    assert d["test"]["true_box"]["mean_dice"] > 0.8 and d["test"]["fill_box"]["mean_dice"] > 0.95
    for job in ("fair", "main"):
        assert train(config(root, job), make=Colours)
        r = finish(config(root, job), make=Colours)
        assert (
            r["views"]["whole"]["photos"] == (18 if job == "fair" else 12)
            and r["views"]["whole"]["top1"] > 0.8
        )
        assert not (out / job / "last.pt").exists() and (out / job / "final.pt").exists()
        assert ("our_112" in r) == (job == "fair")
    res = print_results(out)
    assert set(res["diseases"]) == {"fair", "main"} and "85.6" in capsys.readouterr().out


def test_missing_boxes_stop_the_scoring(data):
    root, _, _ = data
    box_dice(config(root, "boxes", shard=0, shards=2), mark=dark)
    train(config(root, "main", epochs=1), make=Colours)
    with pytest.raises(AssertionError, match="no box"):
        finish(config(root, "main"), make=Colours)


def test_training_in_parts_equals_one_run(data):
    root, _, _ = data
    one, two = config(root, "main", epochs=4), config(root, "main", epochs=4, part_epochs=2)
    two.out_dir = str(root / "parts")
    torch.manual_seed(1)
    start = Colours(2).state_dict()

    def make(n, *a, **k):
        m = Colours(n)
        m.load_state_dict(start)
        return m

    assert train(one, make)
    assert not train(two, make) and train(two, make)
    a, b = (torch.load(root / d / "main" / "final.pt", weights_only=True) for d in ("out", "parts"))
    assert all(torch.equal(a[k], b[k]) for k in a)
