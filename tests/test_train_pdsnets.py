import json

import numpy as np
import pytest
import torch
from PIL import Image

from agricl.data.pdsnets import load_records
from agricl.evaluation.metrics import dice
from agricl.models.leaf_spot_net import LeafSpotNet
from agricl.models.linknet import LinkNet18
from agricl.training.train_pdsnets import (
    CLASSES,
    PdsConfig,
    augment,
    confusion,
    f1_iou,
    load_photos,
    run,
    run_all,
    soft_dice_loss,
    split_records,
    summarize,
    table,
)


@pytest.fixture
def root(tmp_path):
    """10 photos per disease: green leaf square on black, with a red spot."""
    for d in ("wheat_stripe_rust", "cedar_apple_rust"):
        f = tmp_path / "Dataset" / d
        f.mkdir(parents=True)
        for i in range(10):
            img, lab = np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64), np.uint8)
            img[10:54, 10:54], lab[10:54, 10:54] = (30, 160, 30), 127
            img[20 + i : 32 + i, 24:40], lab[20 + i : 32 + i, 24:40] = (200, 40, 20), 255
            Image.fromarray(img).save(f / f"p{i}.jpg", quality=95)
            Image.fromarray(lab).save(f / f"p{i}_label.png")
    return tmp_path / "Dataset"


def test_split_is_60_40_and_dev_never_uses_test_photos(root):
    recs = [r for r in load_records(root) if r.disease == "apple rust"]
    train, test = split_records(recs, 0)
    assert (len(train), len(test)) == (6, 4) and not set(train) & set(test)
    assert split_records(recs[::-1], 0) == (train, test)  # does not depend on the file order
    assert split_records(recs, 1)[1] != test
    dev_train, dev_test = split_records(recs, 0, dev=True)
    assert set(dev_train) | set(dev_test) == set(train) and not set(dev_train) & set(dev_test)


def test_augment_moves_photo_and_label_together(root):
    x, y = load_photos(load_records(root)[:8], 64)
    assert x.dtype == y.dtype == torch.uint8 and set(y.unique().tolist()) == {0, 1, 2}
    torch.manual_seed(0)
    for strong in (False, True):
        ax, ay = augment(x.float() / 255, y, strong)
        assert ax.shape == x.shape and ay.shape == y.shape and not torch.equal(ay, y.long())
        red = ax[:, 0] > ax[:, 1] + 0.2  # the spot is the only red thing
        assert dice(red.numpy(), (ay == 2).numpy()) > 0.93
        assert (ay == 2).any(dim=(1, 2)).all()


def test_scores_match_the_dice_formula():
    rng = np.random.default_rng(0)
    p, t = rng.integers(0, 3, (2, 20, 20))
    f1, iou = f1_iou(confusion(p, t))
    for c in range(3):
        assert f1[c] == pytest.approx(dice(p == c, t == c), abs=1e-6)
        assert iou[c] == pytest.approx(((p == c) & (t == c)).sum() / ((p == c) | (t == c)).sum())
    s = summarize([confusion(t, t), confusion(t[::-1], t[::-1])])
    assert s["f1_mean"] == s["spots_f1_per_photo"] == 1.0 and s["severity_rmse"] == 0.0


def test_soft_dice_loss():
    y = torch.randint(0, 3, (2, 8, 8))
    right = 20.0 * torch.nn.functional.one_hot(y, 3).permute(0, 3, 1, 2)
    assert soft_dice_loss(right, y) < 0.01 < 0.9 < soft_dice_loss(-right, y) + 0.3


class FakeBase(torch.nn.Module):
    """Same parts and sizes as LesionSAM2UNet."""

    def __init__(self):
        super().__init__()
        c = lambda i, s: torch.nn.Conv2d(i, 64, s, s)
        self.stages = torch.nn.ModuleList([c(3, 4), c(3, 8), c(3, 16), c(3, 32)])
        self.encoder = lambda x: [s(x) for s in self.stages]
        self.rfb1 = self.rfb2 = self.rfb3 = self.rfb4 = torch.nn.Identity()
        up = lambda a, b: torch.nn.functional.interpolate(a, size=b.shape[-2:]) + b
        self.up1 = self.up2 = self.up3 = up
        self.side1, self.side2, self.head = (torch.nn.Conv2d(64, 1, 1) for _ in range(3))


def test_leaf_spot_net_answers_at_full_size():
    m = LeafSpotNet(FakeBase())
    outs = m(torch.zeros(2, 3, 64, 64))
    assert [tuple(o.shape) for o in outs] == [(2, 3, 64, 64)] * 3
    sum(o.sum() for o in outs).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    assert not any(p.requires_grad for p in m.base.head.parameters())


def test_training_learns_and_writes_the_result(root, tmp_path):
    out = tmp_path / "out"
    for model, net, epochs in (("linknet", None, 12), ("ours", LeafSpotNet(FakeBase()), 30)):
        cfg = PdsConfig(
            str(root),
            str(out),
            model,
            "apple rust",
            img_size=64,
            epochs=epochs,
            batch_size=3,
            lr=3e-3,
            ema=0.9,
        )
        res = run(cfg, net)
        assert res["loss"][-1] < 0.7 * res["loss"][0] and res["plain"]["photos"] == 4
        assert res["plain"]["f1"]["spots"] > 0.4
        assert json.loads((out / f"{cfg.name}.json").read_text())["train_photos"] == 6
        assert (out / f"{cfg.name}.pt").exists() and len(list(out.glob(f"{cfg.name}_*.png"))) == 3


def test_run_all_uses_processes_and_table_averages(root, tmp_path, capsys):
    out = tmp_path / "out"
    cfgs = [
        PdsConfig(str(root), str(out), "linknet", d, seed=s, img_size=64, epochs=1, batch_size=3)
        for s in (0, 1)
        for d in ("apple rust", "wheat stripe rust")
    ]
    bad = PdsConfig(str(root), str(out), "linknet", "no such disease", img_size=64, epochs=1)
    assert run_all([*cfgs[:3], bad], gpus=0) == [bad.name]
    assert table(out)["linknet"]["draws"] == [0]  # draw 1 misses a disease
    assert run_all(cfgs, gpus=0) == []
    assert capsys.readouterr().out.count("already done") == 3
    t = table(out)["linknet"]
    assert t["draws"] == [0, 1] and t["diseases"] == 2 and table(out, dev=True) == {}
    want = [json.loads((out / f"{c.name}.json").read_text())["plain"]["f1"]["spots"] for c in cfgs]
    assert t["plain"]["spots"]["mean"] == pytest.approx(100 * np.mean(want))
    assert (
        set(t["plain"]["spots_by_disease"]) == {"apple rust", "wheat stripe rust"}
        and len(CLASSES) == 3
    )


def test_linknet_still_has_one_class_by_default():
    assert LinkNet18(pretrained=False)(torch.zeros(1, 3, 64, 64)).shape == (1, 1, 64, 64)
