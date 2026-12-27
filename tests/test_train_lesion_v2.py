import json
import random

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from agricl.data.healthy import Item  # noqa: E402
from agricl.training import train_lesion_v2 as v2  # noqa: E402
from agricl.evaluation.metrics import dice  # noqa: E402
from agricl.training.train_lesion_v2 import (
    FlipAverage,
    MixedLesionDataset,
    V2Config,
    WeightAverage,  # noqa: E402
    best_threshold,
    build_splits,
    compare,
    dice_loss,  # noqa: E402
    dice_report,
    sample_weights,
    total_loss,
    train,
    zoom_box,
)

HEADER = "Name,Index,Plant,Disease,Resolution,Label file,Mask ratio,URL,License,Split\n"


def make_data(tmp_path):
    """8 PlantSeg-like photos (red square = lesion), one of them a held-out disease, and 6 healthy photos."""
    root, lines, rng = tmp_path / "plantseg", [HEADER], np.random.default_rng(0)
    rows = (
        [("Training", "wheat leaf rust")] * 4
        + [("Validation", "wheat leaf rust")] * 2
        + [("Test", "wheat leaf rust"), ("Training", "apple rust")]
    )
    for i, (split, disease) in enumerate(rows):
        sd = {"Training": "train", "Validation": "val", "Test": "test"}[split]
        for k in ("images", "annotations"):
            (root / k / sd).mkdir(parents=True, exist_ok=True)
        n = 8 + 4 * (i % 4)
        img, mask = np.full((64, 48, 3), (40, 140, 40), np.uint8), np.zeros((64, 48), np.uint8)
        y, x = rng.integers(0, 64 - n), rng.integers(0, 48 - n)
        img[y : y + n, x : x + n], mask[y : y + n, x : x + n] = (200, 30, 30), 8
        Image.fromarray(img).save(root / "images" / sd / f"p{i}.png")
        Image.fromarray(mask).save(root / "annotations" / sd / f"m{i}.png")
        lines.append(
            f"p{i}.png,7,Wheat,{disease},64x48,m{i}.png,{n * n / (64 * 48)},http://x,CC-BY-NC,{split}\n"
        )
    (root / "Metadata.csv").write_text("".join(lines), encoding="utf-8")
    healthy = []
    for i in range(6):
        p = tmp_path / f"h{i}.png"
        Image.new("RGB", (40, 40), (30, 150, 30)).save(p)
        healthy.append(Item(p, "wheat", True, "plantwild", ("train", "val", "test")[i % 3]))
    healthy.append(
        Item(tmp_path / "sick.png", "wheat", False, "mpd", "train")
    )  # diseased without a mask: never used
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
    assert sample_weights([0.0001, 0.01], 0)[0] == pytest.approx(
        0.5
    )  # a tiny lesion does not take over
    assert np.allclose(sample_weights([0.01, 0.9], 0, small_power=0), 0.5)


def test_splits_keep_held_out_diseases_and_unmasked_photos_out(tmp_path):
    root, healthy = make_data(tmp_path)
    s = build_splits(V2Config(str(root), str(tmp_path / "o")), healthy)
    assert {k: len(v) for k, v in s.items()} == {
        "train": 4,
        "val": 2,
        "test_seen": 1,
        "unseen": 1,
        "healthy_train": 2,
        "healthy_val": 2,
        "healthy_test": 2,
    }
    assert all(r.disease != "apple rust" for k in ("train", "val", "test_seen") for r in s[k])
    assert not any("sick" in str(p) for p in s["healthy_train"])


def test_healthy_photos_have_an_empty_mask(tmp_path):
    root, healthy = make_data(tmp_path)
    s = build_splits(V2Config(str(root), "o"), healthy)
    ds = MixedLesionDataset(s["train"], s["healthy_train"], 32)
    assert len(ds) == 6 and ds[0]["image"].shape == (3, 32, 32)
    assert all(ds[i]["mask"].sum() > 0 for i in range(4)) and all(
        ds[i]["mask"].sum() == 0 for i in (4, 5)
    )


def test_zoom_keeps_the_photo_and_its_mask_together(tmp_path):
    mask = np.zeros((60, 90), np.uint8)
    mask[50:52, 3:5] = 1
    for _ in range(200):
        top, left, h, w = zoom_box(mask, 0.4)
        assert 0 <= top <= 60 - h and 0 <= left <= 90 - w and 24 <= h <= 60 and 36 <= w <= 90
        assert mask[
            top : top + h, left : left + w
        ].any()  # a zoomed photo always shows part of a lesion
    assert zoom_box(np.zeros((60, 90)), 1.0) == (0, 0, 60, 90)
    root, healthy = make_data(tmp_path)
    s = build_splits(V2Config(str(root), "o"), healthy)
    ds = MixedLesionDataset(s["train"], s["healthy_train"], 64, zoom_p=1.0)
    ds.jitter = lambda im: im
    for i in list(range(4)) * 5:  # the red square is the lesion: colour and mask must still agree
        b = ds[i]
        red = b["image"][0] > b["image"][1]
        assert ((red == (b["mask"][0] > 0)).float().mean()) > 0.93


def test_weight_average_and_swap():
    m = Tiny()
    avg = WeightAverage(m, 0.5)
    start = m.head.weight.detach().clone()
    assert "encoder.weight" not in avg.avg  # frozen weights are not copied
    with torch.no_grad():
        m.head.weight += 1
    avg.update(m)
    now = m.head.weight.detach().clone()
    avg.swap(m)
    assert torch.allclose(m.head.weight, start + 1 - 2 / 11) and torch.allclose(
        avg.avg["head.weight"], now
    )
    avg.swap(m)
    assert torch.equal(m.head.weight, now)


def test_flip_average_and_threshold(tmp_path):
    class Left(torch.nn.Module):  # says "lesion" (p = 0.88) on the left half only
        def forward(self, x):
            o = torch.full_like(x[:, :1], -2.0)
            o[..., : x.shape[-1] // 2] = 2.0
            return o

    x = torch.zeros(1, 3, 8, 8)
    p = torch.sigmoid(FlipAverage(Left())(x))[0, 0, 0]
    a, b = torch.sigmoid(torch.tensor(2.0)), torch.sigmoid(torch.tensor(-2.0))
    assert torch.allclose(p[:4], (2 * a + b) / 3) and torch.allclose(p[4:], (a + 2 * b) / 3)
    assert (
        FlipAverage(Left(), threshold=0.3)(x) > 0
    ).all()  # 0.37 on the right passes a cut-off of 0.3
    assert (FlipAverage(Left(), threshold=0.5)(x) > 0)[..., 4:].sum() == 0

    class Red(
        torch.nn.Module
    ):  # 0.62 on the lesion, 0.38 elsewhere: any cut-off between is perfect
        def forward(self, x):
            return torch.where(x[:, :1] > x[:, 1:2], 0.5, -0.5)

    root, healthy = make_data(tmp_path)
    t, d = best_threshold(Red(), build_splits(V2Config(str(root), "o"), healthy)["val"], 64, "cpu")
    assert 0.38 < t < 0.62 and d > 0.9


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
    dice_loss(
        x, torch.zeros(1, 1, 8, 8)
    ).backward()  # a batch of healthy photos only must not break training
    assert torch.isfinite(x.grad).all()


def test_dice_report_matches_pixel_counts():
    rng, rows, n_inter, n_sum, bg = np.random.default_rng(1), [], 0, 0, []
    for _ in range(5):
        g, p = rng.random((20, 20)) < 0.3, rng.random((20, 20)) < 0.4
        rows.append(
            {"dice": dice(p, g), "true_share": 100 * g.mean(), "pred_share": 100 * p.mean()}
        )
        n_inter, n_sum = n_inter + (p & g).sum(), n_sum + p.sum() + g.sum()
        bg.append(dice(~p, ~g))
    r = dice_report(rows)
    assert r["pooled_dice"] == pytest.approx(2 * n_inter / n_sum)
    assert r["background_dice"] == pytest.approx(np.mean(bg))
    assert r["with_background"] == pytest.approx((np.mean(bg) + r["mean_dice"]) / 2)
    assert sum(g["images"] for g in r["by_lesion_size"].values()) == 5


def test_train_resume_and_compare(tmp_path):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(
        str(root),
        str(tmp_path / "out"),
        img_size=32,
        batch_size=2,
        epochs=2,
        lr=0.05,
        workers=0,
        amp=False,
    )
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
    assert (
        res["new"]["test_seen_no_copies"]["images"] == 0
        and res["new"]["unseen_no_copies"]["images"] == 1
    )


class FakeScaler:
    """A GPU loss scaler that skips the first `bad` steps, the way half precision does at the start."""

    def __init__(self, bad):
        self.bad, self.value = bad, 65536.0

    def __call__(self, *args, **kwargs):
        return self

    def is_enabled(self):
        return False

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def get_scale(self):
        return self.value

    def step(self, opt):
        self.skip = self.bad > 0
        if not self.skip:
            opt.step()

    def update(self):
        if self.skip:
            self.bad, self.value = self.bad - 1, self.value / 2

    def state_dict(self):
        return {}


def test_skipped_steps_are_counted_and_a_stuck_run_stops(tmp_path, monkeypatch):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(
        str(root), str(tmp_path / "a"), img_size=32, batch_size=2, epochs=2, lr=0.05, workers=0
    )
    s = build_splits(cfg, healthy)
    monkeypatch.setattr(torch.amp, "GradScaler", FakeScaler(3))
    train(cfg, s, Tiny())
    hist = json.loads((tmp_path / "a" / "history.json").read_text())
    assert sum(h.get("skipped_steps", 0) for h in hist) == 3
    ck = torch.load(tmp_path / "a" / "last.pt", weights_only=True)
    assert (
        ck["ema_steps"] == ck["sched"]["last_epoch"] == 1
    )  # 2 epochs x 2 steps, 3 of them skipped
    cfg.out_dir, cfg.epochs = str(tmp_path / "b"), 50
    monkeypatch.setattr(torch.amp, "GradScaler", FakeScaler(10**6))
    with pytest.raises(RuntimeError, match="not learning"):
        train(cfg, s, Tiny())


def test_time_limit_stops_after_an_epoch(tmp_path):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(
        str(root),
        str(tmp_path / "out"),
        img_size=32,
        batch_size=2,
        epochs=5,
        workers=0,
        amp=False,
        max_hours=0,
    )
    train(cfg, build_splits(cfg, healthy), Tiny())
    assert (
        len(json.loads((tmp_path / "out" / "history.json").read_text())) == 2
    )  # epoch 0 and epoch 1


def test_training_in_parts(tmp_path, monkeypatch):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(
        str(root),
        str(tmp_path / "out"),
        img_size=32,
        batch_size=2,
        epochs=5,
        lr=0.05,
        workers=0,
        amp=False,
    )
    s = build_splits(cfg, healthy)
    calls, first_draw = [], []

    def fresh(job, out_dir, cfg, splits):  # the same part, without the new process
        calls.append(cfg.part_epochs)
        train(cfg, splits, Tiny())
        first_draw.append(random.random())
        return (
            -9 if len(calls) == 1 else 0
        )  # killed after its last epoch was saved: must simply continue

    monkeypatch.setattr(v2, "_fresh", fresh)
    v2.train_in_parts(cfg, s, part_epochs=2)
    hist = json.loads((tmp_path / "out" / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1, 2, 3, 4, 5] and calls == [2, 2, 2]
    assert len(set(first_draw)) == 3  # every part draws other photos
    assert not (tmp_path / "out" / "last.tmp").exists()
    ck = torch.load(tmp_path / "out" / "last.pt", weights_only=True)
    assert (
        ck["sched"]["last_epoch"] == 5 * 2
    )  # the learning rate goes on where the part before stopped
    v2.train_in_parts(cfg, s)  # finished: nothing to do
    assert len(calls) == 3
    monkeypatch.setattr(v2, "_fresh", lambda *a, **k: 1)
    cfg.epochs = 6
    with pytest.raises(RuntimeError, match="epoch 6"):
        v2.train_in_parts(cfg, s)


def test_jobs_run_in_a_new_process(tmp_path, capfd):
    """The real new process: it reads the job, runs it, and its messages and failures come back."""
    root, healthy = make_data(tmp_path)
    cfg = V2Config(
        str(root),
        str(tmp_path / "out"),
        repo_dir=str(tmp_path / "no-such-repo"),
        img_size=32,
        workers=0,
    )
    s = build_splits(cfg, healthy)
    assert (
        v2._fresh("train", cfg.out_dir, cfg=cfg, splits=s) != 0
    )  # no SAM2 code here, so loading the model fails
    shown = capfd.readouterr().out
    assert "'train': 4" in shown and "Traceback" in shown
    assert not list((tmp_path / "out").glob("*.pkl"))


def test_score_adds_to_the_results(tmp_path, monkeypatch):
    root, healthy = make_data(tmp_path)
    cfg = V2Config(str(root), str(tmp_path / "out"), img_size=32, workers=0)
    s = build_splits(cfg, healthy)
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(v2, "load_model", lambda cfg, path: Tiny())
    for name in ("v1", "v2"):
        v2.score(cfg, s, name, "x.pt", 32, {"p6.png"})
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert (
        set(res) == {"v1", "v1_flips", "v2", "v2_flips"} and "unseen_no_copies" in res["v2_flips"]
    )
