import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from agricl.data.healthy import Item  # noqa: E402
from agricl.metrics import dice  # noqa: E402
from agricl.train_lesion_v2 import (MixedLesionDataset, V2Config, build_splits, compare, dice_loss,  # noqa: E402
                                    dice_report, sample_weights, total_loss, train)

HEADER = "Name,Index,Plant,Disease,Resolution,Label file,Mask ratio,URL,License,Split\n"


def make_data(tmp_path):
    """8 PlantSeg-like photos (red square = lesion), one of them a held-out disease, and 6 healthy photos."""
    root, lines, rng = tmp_path / "plantseg", [HEADER], np.random.default_rng(0)
    rows = [("Training", "wheat leaf rust")] * 4 + [("Validation", "wheat leaf rust")] * 2 + [
        ("Test", "wheat leaf rust"), ("Training", "apple rust")]
    for i, (split, disease) in enumerate(rows):
        sd = {"Training": "train", "Validation": "val", "Test": "test"}[split]
        for k in ("images", "annotations"):
            (root / k / sd).mkdir(parents=True, exist_ok=True)
        n = 8 + 4 * (i % 4)
        img, mask = np.full((64, 48, 3), (40, 140, 40), np.uint8), np.zeros((64, 48), np.uint8)
        y, x = rng.integers(0, 64 - n), rng.integers(0, 48 - n)
        img[y:y + n, x:x + n], mask[y:y + n, x:x + n] = (200, 30, 30), 8
        Image.fromarray(img).save(root / "images" / sd / f"p{i}.png")
        Image.fromarray(mask).save(root / "annotations" / sd / f"m{i}.png")
        lines.append(f"p{i}.png,7,Wheat,{disease},64x48,m{i}.png,{n * n / (64 * 48)},http://x,CC-BY-NC,{split}\n")
    (root / "Metadata.csv").write_text("".join(lines), encoding="utf-8")
    healthy = []
    for i in range(6):
        p = tmp_path / f"h{i}.png"
        Image.new("RGB", (40, 40), (30, 150, 30)).save(p)
        healthy.append(Item(p, "wheat", True, "plantwild", ("train", "val", "test")[i % 3]))
    healthy.append(Item(tmp_path / "sick.png", "wheat", False, "mpd", "train"))  # diseased without a mask: never used
    return root, healthy


class Tiny(torch.nn.Module):
    """Stands in for SAM2-UNet: three outputs, one frozen layer."""

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 3, 1)
        self.encoder.weight.requires_grad = self.encoder.bias.requires_grad = False
        self.head = torch.nn.Conv2d(3, 1, 1)

    def forward(self, x):
        o = self.head(self.encoder(x))
        return o, o, o


def test_sample_weights():
    w = sample_weights([0.01, 0.25, 0.25], n_healthy=2, small_power=0.5, healthy_share=0.2)
    assert w.sum() == pytest.approx(1) and w[3:].sum() == pytest.approx(0.2)
    assert w[0] / w[1] == pytest.approx(5)
    assert sample_weights([0.0001, 0.01], 0)[0] == pytest.approx(0.5)  # a tiny lesion does not take over
    assert np.allclose(sample_weights([0.01, 0.9], 0, small_power=0), 0.5)


def test_splits_keep_held_out_diseases_and_unmasked_photos_out(tmp_path):
    root, healthy = make_data(tmp_path)
    s = build_splits(V2Config(str(root), str(tmp_path / "o")), healthy)
    assert {k: len(v) for k, v in s.items()} == {"train": 4, "val": 2, "test_seen": 1, "unseen": 1,
                                                 "healthy_train": 2, "healthy_val": 2, "healthy_test": 2}
    assert all(r.disease != "apple rust" for k in ("train", "val", "test_seen") for r in s[k])
    assert not any("sick" in str(p) for p in s["healthy_train"])


def test_healthy_photos_have_an_empty_mask(tmp_path):
    root, healthy = make_data(tmp_path)
    s = build_splits(V2Config(str(root), "o"), healthy)
    ds = MixedLesionDataset(s["train"], s["healthy_train"], 32)
    assert len(ds) == 6 and ds[0]["image"].shape == (3, 32, 32)
    assert all(ds[i]["mask"].sum() > 0 for i in range(4)) and all(ds[i]["mask"].sum() == 0 for i in (4, 5))


def test_dice_loss_ignores_healthy_photos():
    mask = torch.zeros(2, 1, 8, 8)
    mask[0, :, :4] = 1
    good = torch.where(mask > 0, 20.0, -20.0)
    assert dice_loss(good, mask).item() < 0.01
    bad_on_healthy = good.clone()
    bad_on_healthy[1] = 20.0
    assert dice_loss(bad_on_healthy, mask).item() < 0.01  # left to the structure loss
    assert total_loss([bad_on_healthy], mask).item() > total_loss([good], mask).item() + 0.5
    x = torch.zeros(1, 1, 8, 8, requires_grad=True)
    dice_loss(x, torch.zeros(1, 1, 8, 8)).backward()  # a batch of healthy photos only must not break training
    assert torch.isfinite(x.grad).all()


def test_dice_report_matches_pixel_counts():
    rng, rows, n_inter, n_sum, bg = np.random.default_rng(1), [], 0, 0, []
    for _ in range(5):
        g, p = rng.random((20, 20)) < 0.3, rng.random((20, 20)) < 0.4
        rows.append({"dice": dice(p, g), "true_share": 100 * g.mean(), "pred_share": 100 * p.mean()})
        n_inter, n_sum = n_inter + (p & g).sum(), n_sum + p.sum() + g.sum()
        bg.append(dice(~p, ~g))
    r = dice_report(rows)
    assert r["pooled_dice"] == pytest.approx(2 * n_inter / n_sum)
    assert r["background_dice"] == pytest.approx(np.mean(bg))
    assert r["with_background"] == pytest.approx((np.mean(bg) + r["mean_dice"]) / 2)
    assert sum(g["images"] for g in r["by_lesion_size"].values()) == 5


def test_train_resume_and_compare(tmp_path):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(str(root), str(tmp_path / "out"), img_size=32, batch_size=2, epochs=2, lr=0.05, workers=0, amp=False)
    s = build_splits(cfg, healthy)
    model = train(cfg, s, Tiny())
    hist = json.loads((tmp_path / "out" / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1, 2]
    cfg.epochs = 3
    train(cfg, s, Tiny())  # a fresh model picks up last.pt
    hist = json.loads((tmp_path / "out" / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1, 2, 3]
    res = compare(cfg, s, {"old": (Tiny(), 32), "new": (model, 32)})
    assert res["new"]["test_seen"]["images"] == res["new"]["unseen"]["images"] == 1
    assert res["new"]["healthy_test"]["images"] == 2 and "unseen_no_copies" not in res["new"]
    res = compare(cfg, s, {"new": (model, 32)}, copied={"p6.png"})  # p6 is the only seen test photo
    assert res["new"]["test_seen_no_copies"]["images"] == 0 and res["new"]["unseen_no_copies"]["images"] == 1


def test_time_limit_stops_after_an_epoch(tmp_path):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(str(root), str(tmp_path / "out"), img_size=32, batch_size=2, epochs=5, workers=0, amp=False,
                   max_hours=0)
    train(cfg, build_splits(cfg, healthy), Tiny())
    assert len(json.loads((tmp_path / "out" / "history.json").read_text())) == 2  # epoch 0 and epoch 1
